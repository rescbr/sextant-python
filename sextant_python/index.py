"""Public surface: SextantIndex (build/open/search/rebuild/fetch)."""
from __future__ import annotations

import ctypes
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import _core
from ._core import (SextantBuildOpts, SextantSearchOpts, SextantFilterColDef,
                    SextantStrValues, SextantSetValues, errbuf, check,
                    COL_INT32, COL_INT64, COL_FLOAT, COL_STRING, COL_SET,
                    COL_BOOL, METRIC_L2SQ, METRIC_IP)
from .errors import SextantError
from .filters import Filter, to_predicates
from .options import BuildOptions, SearchOptions

__all__ = ["Hit", "SextantIndex"]

_CHUNK = 65536  # rows per sextant_build_push call

# Engine result contract (format v2, sextant_c.h): unique row_ids, ordered
# by (distance asc, row_id desc on exact ties), at most min(shortlist,
# out_capacity) unique rows written. Results are taken as-is.

_NP_COL_TYPES = [
    (np.dtype(np.int32), COL_INT32),
    (np.dtype(np.int64), COL_INT64),
    (np.dtype(np.float32), COL_FLOAT),
    (np.dtype(np.uint8), COL_BOOL),
]


@dataclass(frozen=True)
class Hit:
    """One search result. distance is squared L2 (or inner product with
    metric="ip"); smaller is better."""
    row_id: int
    distance: float


# ---------------------------------------------------------------------------
# Column marshalling
# ---------------------------------------------------------------------------

class _ColSpec:
    """Resolved filter column: name, SEXTANT_COL_*, and a chunk preparer."""

    def __init__(self, name: str, data):
        self.name = name
        if data is None:
            # Declared but no data: engine fills each chunk with the type
            # default when the per-column filter_values entry is NULL.
            # Declared String (default = empty string).
            self.type = COL_STRING
            self.data = None
            return
        if isinstance(data, np.ndarray):
            for dt, col_t in _NP_COL_TYPES:
                if data.dtype == dt:
                    self.type = col_t
                    self.data = data
                    return
            raise SextantError(
                f"filter column {name!r}: unsupported numpy dtype "
                f"{data.dtype} (use int32/int64/float32/uint8)")
        if isinstance(data, (list, tuple)) and data and \
                isinstance(data[0], (list, tuple, set, frozenset)):
            self.type = COL_SET
            self.data = [[s.encode("utf-8") if isinstance(s, str) else bytes(s)
                          for s in row] for row in data]
            return
        if isinstance(data, (list, tuple)):
            self.type = COL_STRING
            self.data = [s.encode("utf-8") if isinstance(s, str) else bytes(s)
                         for s in data]
            return
        raise SextantError(
            f"filter column {name!r}: expected a numpy array, list of str "
            f"(String column) or list of lists of str (Set column), got "
            f"{type(data).__name__}")

    def chunk(self, lo: int, hi: int):
        """ctypes value pointer for rows [lo, hi), plus keepalive list.
        None means "no data for this chunk" (engine default fill)."""
        if self.data is None:
            return None, []
        keep: list = []
        part = self.data[lo:hi]
        n = hi - lo
        if self.type == COL_STRING:
            joined = b"".join(part)
            buf = ctypes.c_char_p(joined)
            keep.extend((joined, buf))
            base = ctypes.cast(buf, ctypes.c_void_p).value
            offs, off = [], 0
            for s in part:
                offs.append(off)
                off += len(s)
            ptrs = (ctypes.c_char_p * n)(
                *[ctypes.cast(base + o, ctypes.c_char_p) for o in offs])
            lens = (ctypes.c_uint32 * n)(*[len(s) for s in part])
            keep.extend((ptrs, lens))
            sv = SextantStrValues()
            sv.data = ptrs
            sv.lengths = lens
            keep.append(sv)
            return ctypes.cast(ctypes.byref(sv), ctypes.c_void_p), keep
        if self.type == COL_SET:
            flat: List[bytes] = []
            counts = (ctypes.c_uint32 * n)()
            for i, row in enumerate(part):
                counts[i] = len(row)
                flat.extend(row)
            offs_arr = (ctypes.c_uint32 * (n + 1))()
            off = 0
            offs_arr[0] = 0
            for i, row in enumerate(part):
                off += len(row)
                offs_arr[i + 1] = off
            joined = b"".join(flat)
            buf = ctypes.c_char_p(joined)
            keep.extend((joined, buf))
            base = ctypes.cast(buf, ctypes.c_void_p).value
            eoffs, eoff = [], 0
            for s in flat:
                eoffs.append(eoff)
                eoff += len(s)
            ptrs = (ctypes.c_char_p * max(len(flat), 1))(
                *[ctypes.cast(base + o, ctypes.c_char_p) for o in eoffs])
            elens = (ctypes.c_uint32 * max(len(flat), 1))(
                *[len(s) for s in flat])
            keep.extend((counts, offs_arr, ptrs, elens))
            sv = SextantSetValues()
            sv.counts = counts
            sv.offsets = offs_arr
            sv.elem_data = ptrs
            sv.elem_lengths = elens
            keep.append(sv)
            return ctypes.cast(ctypes.byref(sv), ctypes.c_void_p), keep
        arr = np.ascontiguousarray(part)
        keep.append(arr)
        return ctypes.cast(arr.ctypes.data_as(ctypes.c_void_p),
                           ctypes.c_void_p), keep


def _build_tree(out_path: str, vectors: np.ndarray,
                filter_cols: Optional[Dict[str, object]],
                payload: Optional[Sequence], opts: Optional[BuildOptions],
                total_rows: int) -> None:
    """Stream `vectors` through sextant_build_begin/push/finish."""
    bopts = _core.default_build_opts()
    if opts is not None:
        bopts = opts._apply(bopts)
    specs = [_ColSpec(k, v) for k, v in (filter_cols or {}).items()]
    defs = (SextantFilterColDef * max(len(specs), 1))()
    keep_defs: list = [defs]
    for i, sp in enumerate(specs):
        defs[i].name = sp.name.encode("utf-8")
        defs[i].type = sp.type
        defs[i].nullable = 0
        keep_defs.append(defs[i].name)
    err = errbuf()
    builder = _core.f_build_begin(
        ctypes.byref(bopts), vectors.shape[1], defs, len(specs),
        1 if payload is not None else 0, err, len(err))
    if not builder:
        raise SextantError(f"sextant_build_begin failed: "
                           f"{err.value.decode('utf-8', 'replace')}")
    try:
        has_payload = payload is not None
        for lo in range(0, total_rows, _CHUNK):
            hi = min(lo + _CHUNK, total_rows)
            chunk = np.ascontiguousarray(vectors[lo:hi])
            keep: list = [chunk]
            fv = None
            if specs:
                fv = (ctypes.c_void_p * len(specs))()
                keep.append(fv)
                for i, sp in enumerate(specs):
                    ptr, k = sp.chunk(lo, hi)
                    fv[i] = ptr
                    keep.extend(k)
            po = pd = None
            if has_payload:
                blobs = [bytes(payload[j]) for j in range(lo, hi)]
                data = b"".join(blobs)
                offs = (ctypes.c_uint64 * (len(blobs) + 1))()
                off = 0
                offs[0] = 0
                for i, b in enumerate(blobs):
                    off += len(b)
                    offs[i + 1] = off
                # Invariant: n_rows+1 entries, last == total chunk bytes.
                assert offs[len(blobs)] == len(data)
                dbuf = ctypes.create_string_buffer(data, len(data))
                keep.extend((data, offs, dbuf))
                po = offs
                pd = ctypes.cast(dbuf, ctypes.POINTER(ctypes.c_uint8))
            vptr = chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            try:
                ret = _core.f_build_push(
                    builder, vptr, hi - lo,
                    fv if fv is not None else None,
                    po, pd, err, len(err))
                check(ret, err, f"sextant_build_push(rows {lo}..{hi})")
            finally:
                del keep
        ret = _core.f_build_finish(builder, out_path.encode("utf-8"),
                                   err, len(err))
        builder = None  # finish frees the builder on success AND failure
        check(ret, err, "sextant_build_finish")
    except BaseException:
        if builder is not None:
            _core.f_build_abort(builder)
        raise


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

class SextantIndex:
    """faiss-like handle over a built Sextant tree (read-only mmap).

    Thread-safety: ``search``/``fetch_*`` are safe to call concurrently from
    multiple threads on an open handle (search is const on the engine side).
    ``build``/``rebuild``/``close`` are NOT thread-safe — synchronize them
    yourself.

    v1 contract: no incremental adds or deletes. To add or remove data,
    ``rebuild()`` from the full dataset (streaming push-builder, bounded
    RAM; ~30 s for 2.9M x 768 on the reference box).
    """

    def __init__(self, handle, path: str):
        self._h = handle
        self._path = path
        self._locations: Dict[int, tuple] = {}

    # -- lifecycle ----------------------------------------------------------

    @classmethod
    def build(cls, vectors, *, filter_cols=None, payload=None, opts=None,
              path: Optional[str] = None) -> "SextantIndex":
        """Build an index from an (n, dim) float32 array-like, streaming in
        chunks through the engine's push-builder. Returns an OPEN index.

        filter_cols: dict name -> column data. numpy int32/int64/float32/
        uint8(bool) arrays map to numeric/bool columns; a list/tuple of str
        is a String column; a list of list/tuple/set of str is a Set column.
        payload: sequence of bytes-like, one per row.
        """
        vecs = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if vecs.ndim != 2:
            raise SextantError("vectors must be (n, dim); got shape "
                               f"{vecs.shape}")
        if path is None:
            path = str(Path(tempfile.mkdtemp(prefix="sextant-")) /
                       "index.tree")
        n = vecs.shape[0]
        if filter_cols:
            for name, col in filter_cols.items():
                ln = len(col) if hasattr(col, "__len__") else None
                if ln is not None and ln != n:
                    raise SextantError(
                        f"filter column {name!r} has {ln} rows, "
                        f"expected {n}")
        if payload is not None and len(payload) != n:
            raise SextantError(f"payload has {len(payload)} rows, "
                               f"expected {n}")
        _build_tree(path, vecs, filter_cols, payload, opts, n)
        return cls.open(path)

    @classmethod
    def open(cls, path: str, *, leaf_cache_bytes: int = 0,
             plane_cache_bytes: int = 0, writable: bool = False) -> "SextantIndex":
        p = str(path)
        err = errbuf()
        if writable:
            h = _core.f_open_index_rw(p.encode("utf-8"), err, len(err))
        else:
            h = _core.f_open_index(p.encode("utf-8"), leaf_cache_bytes,
                                   plane_cache_bytes, err, len(err))
        if not h:
            raise SextantError(f"open({p!r}) failed: "
                               f"{err.value.decode('utf-8', 'replace')}")
        return cls(h, p)

    # -- mutation (single-writer; needs writable=True at open) ------------

    def insert(self, vectors) -> None:
        """Insert an (n, dim) float32 array-like into a WRITABLE index.
        Row ids are assigned sequentially from the current count. Leaves
        exceeding 2×leaf_capacity are split. Filter columns / payloads
        are not supported on the append path (engine raises). Single-
        writer: no concurrent mutation on the same handle; let the call
        return before the next search."""
        self._require_open()
        vecs = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise SextantError(f"insert vectors must be (n, {self.dim})")
        err = errbuf()
        _core.check(_core.f_insert_batch(self._h, vecs.ctypes.data_as(
            ctypes.POINTER(ctypes.c_float)), vecs.shape[0],
            err, len(err)), err, "insert")

    def delete(self, row_ids) -> None:
        """Delete row ids from a WRITABLE index. Not-found ids are
        skipped (warned by the engine). Search summaries are stale until
        the next vacuum()."""
        self._require_open()
        ids = np.ascontiguousarray(np.asarray(row_ids, dtype=np.uint64))
        ids = ids.reshape(-1)
        err = errbuf()
        _core.check(_core.f_delete_batch(self._h, ids.ctypes.data_as(
            ctypes.POINTER(ctypes.c_uint64)), ids.shape[0],
            err, len(err)), err, "delete")

    def vacuum(self) -> None:
        """Repair stale filter summaries left by delete() on a WRITABLE
        index. Never refits quantizer state (codes ride compaction
        bit-exact)."""
        self._require_open()
        err = errbuf()
        _core.check(_core.f_vacuum(self._h, err, len(err)), err, "vacuum")

    def close(self) -> None:
        if getattr(self, "_h", None):
            _core.f_close_index(self._h)
            self._h = None
            self._locations = {}

    def __enter__(self) -> "SextantIndex":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):  # best-effort; avoid cycles for deterministic close
        try:
            self.close()
        except Exception:
            pass

    # -- search ---------------------------------------------------------------

    def _search_opts(self, k: int, opts: Optional[SearchOptions]
                     ) -> SextantSearchOpts:
        s = _core.default_search_opts()
        if opts is not None:
            s = opts._apply(s)
        s.k = k
        return s

    def search(self, query, k: int = 10, *, opts: Optional[SearchOptions] = None,
               where: Optional[List[Filter]] = None):
        """Search. 1-D query -> list[Hit]; (m, dim) 2-D input -> list of
        per-query lists (batch path). `where` is a conjunct list of Filters
        (ignored for batch only in that batch shares one predicate list —
        it applies to all queries in the batch).

        Results carry unique row_ids, ordered by the engine contract
        (distance ascending, row_id descending on exact ties), at most k.
        Single-query searches use sextant_search2 so row locations are
        available to fetch_vector/fetch_payload afterwards."""
        self._require_open()
        q = np.ascontiguousarray(np.asarray(query, dtype=np.float32))
        if q.ndim == 1:
            return self._search_one(q, k, opts, where)
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise SextantError(f"query must be 1-D (dim,) or 2-D (m, dim); "
                               f"got shape {q.shape}, index dim {self.dim}")
        return self._search_batch(q, k, opts, where)

    def _search_one(self, q: np.ndarray, k, opts, where):
        if q.shape[0] != self.dim:
            raise SextantError(f"query dim {q.shape[0]} != index dim "
                               f"{self.dim}")
        s = self._search_opts(k, opts)
        preds, npred, keep = to_predicates(where or [])
        rids = (ctypes.c_uint64 * k)()
        dists = (ctypes.c_float * k)()
        leafs = (ctypes.c_void_p * k)()
        slots = (ctypes.c_uint32 * k)()
        try:
            err = errbuf()
            n = check(_core.f_search2(
                self._h, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(s), preds, npred, rids, dists, leafs, slots,
                k, err, len(err)), err, "search")
        finally:
            del keep
        self._locations = {int(rids[i]): (leafs[i], int(slots[i]))
                           for i in range(n)}
        return [Hit(int(rids[i]), float(dists[i])) for i in range(n)]

    def _search_batch(self, q: np.ndarray, k, opts, where):
        s = self._search_opts(k, opts)
        m = q.shape[0]
        preds, npred, keep = to_predicates(where or [])
        rids = (ctypes.c_uint64 * (m * k))()
        dists = (ctypes.c_float * (m * k))()
        nper = (ctypes.c_uint32 * m)()
        try:
            err = errbuf()
            check(_core.f_search_batch(
                self._h, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                m, ctypes.byref(s), preds, npred, rids, dists, k, nper,
                err, len(err)), err, "search_batch")
        finally:
            del keep
        return [[Hit(int(rids[i * k + j]), float(dists[i * k + j]))
                 for j in range(nper[i])] for i in range(m)]

    # -- fetch ------------------------------------------------------------------

    def _loc(self, row_id: int) -> tuple:
        try:
            return self._locations[row_id]
        except KeyError:
            raise SextantError(
                f"no location for row {row_id}: locations are only recorded "
                "by the most recent single-query search; run "
                "idx.search(one_query, ...) first") from None

    def fetch_payload(self, row_id: int) -> bytes:
        """Exact payload blob for a row returned by the most recent
        single-query search. Two-call pattern: capacity-0 call returns the
        full size, then the buffer call copies it."""
        self._require_open()
        leaf, slot = self._loc(row_id)
        size = _core.f_fetch_payload(self._h, leaf, slot, None, 0)
        if size == 0:
            return b""
        buf = ctypes.create_string_buffer(size)
        got = _core.f_fetch_payload(self._h, leaf, slot, buf, size)
        if got < 0:
            raise SextantError(f"fetch_payload(row {row_id}) failed")
        return buf.raw[:got]

    def fetch_vector(self, row_id: int) -> np.ndarray:
        """Decoded stored vector (dim float32). Stored codes are lossy
        (~1e-2 relative error vs the original)."""
        self._require_open()
        leaf, slot = self._loc(row_id)
        out = np.empty(self.dim, dtype=np.float32)
        err = errbuf()
        check(_core.f_fetch_vector(
            self._h, leaf, slot,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))),
            err, f"fetch_vector(row {row_id})")
        return out

    # -- rebuild ------------------------------------------------------------------

    def rebuild(self, vectors, *, filter_cols=None, payload=None,
                opts=None) -> None:
        """Rebuild the index from the caller-supplied FULL dataset (no
        incremental adds in v1): streams through the push-builder into a
        sibling temp path, opens the new tree, then atomically swaps the
        handle (old file stays on disk, untouched). On failure the old
        handle stays open. Not thread-safe."""
        self._require_open()
        vecs = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise SextantError(f"rebuild vectors must be (n, {self.dim})")
        d = Path(self._path).parent
        new_dir = tempfile.mkdtemp(prefix="sextant-rebuild-", dir=d)
        new_path = str(Path(new_dir) / "index.tree")
        _build_tree(new_path, vecs, filter_cols, payload, opts, vecs.shape[0])
        new_idx = self.open(new_path)  # open before closing old
        old = self._h
        self._h = new_idx._h
        self._path = new_path
        self._locations = {}
        new_idx._h = None  # this wrapper must not close the adopted handle
        _core.f_close_index(old)

    # -- properties -------------------------------------------------------------

    def _require_open(self) -> None:
        if not getattr(self, "_h", None):
            raise SextantError("index is closed")

    @property
    def dim(self) -> int:
        self._require_open()
        return int(_core.f_index_dim(self._h))

    @property
    def count(self) -> int:
        """Logical row count (closure-replicated slots not counted)."""
        self._require_open()
        return int(_core.f_index_count(self._h))

    @property
    def uuid(self) -> str:
        self._require_open()
        buf = ctypes.create_string_buffer(33)
        ret = _core.f_index_uuid(self._h, buf, len(buf))
        if ret < 0:
            raise SextantError("failed to read index uuid")
        return buf.value.decode("ascii")

    @property
    def metric(self) -> str:
        self._require_open()
        m = _core.f_index_metric(self._h)
        if m < 0:
            raise SextantError("failed to read index metric")
        return "ip" if m == METRIC_IP else "l2sq"

    @property
    def code_size(self) -> int:
        self._require_open()
        return int(_core.f_index_code_size(self._h))

    @property
    def path(self) -> str:
        return self._path

    @property
    def columns(self) -> Dict[str, str]:
        """Declared filter columns: name -> type string."""
        self._require_open()
        n = _core.f_index_filter_col_count(self._h)
        names = ["int32", "int64", "float", "string", "set", "bool"]
        out: Dict[str, str] = {}
        for i in range(n):
            nb = ctypes.create_string_buffer(128)
            t = ctypes.c_int()
            nullable = ctypes.c_int()
            ret = _core.f_index_filter_col(self._h, i, nb, len(nb),
                                           ctypes.byref(t),
                                           ctypes.byref(nullable))
            if ret < 0:
                raise SextantError(f"failed to read filter column {i}")
            out[nb.value.decode("utf-8")] = names[t.value]
        return out

    @property
    def threads(self) -> int:
        """Process-wide scan pool thread count (shared by all indexes)."""
        return int(_core.f_scan_pool_threads())

    @threads.setter
    def threads(self, n: int) -> None:
        _core.f_scan_pool_set_threads(int(n))

    def __repr__(self) -> str:
        try:
            return (f"SextantIndex(dim={self.dim}, count={self.count}, "
                    f"metric={self.metric!r}, path={self._path!r})")
        except SextantError:
            return f"SextantIndex(closed, path={self._path!r})"


def set_threads(n: int) -> int:
    """Resize the process-wide scan pool; returns the new thread count."""
    return int(_core.f_scan_pool_set_threads(int(n)))


def get_threads() -> int:
    return int(_core.f_scan_pool_threads())
