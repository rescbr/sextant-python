"""Public surface: SextantIndex (build/open/search/rebuild/fetch/scheduler)."""
from __future__ import annotations

import ctypes
import os
import shutil
import weakref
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
        self.nulls = None  # per-row NULL flags (uint8) when any row is None
        if data is None:
            # All-NULL column (declared String, nullable=1; build pushes
            # all-1 validity flags via sextant_build_push_validity).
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
        if isinstance(data, (list, tuple)):
            first = next((x for x in data if x is not None), None)
            if isinstance(first, (list, tuple, set, frozenset)):
                self.type = COL_SET
                if any(row is None for row in data):
                    self.nulls = np.fromiter(
                        (row is None for row in data), dtype=np.uint8,
                        count=len(data))
                encoded_rows: List[List[bytes]] = []
                for row_idx, row in enumerate(data):
                    if row is None:
                        encoded_rows.append([])
                        continue
                    if not isinstance(row, (list, tuple, set, frozenset)):
                        raise SextantError(
                            f"filter column {name!r} row {row_idx}: expected "
                            f"a list/set of str or bytes (or None for NULL), "
                            f"got {type(row).__name__}")
                    enc_row: List[bytes] = []
                    for s in row:
                        if s is None:
                            raise SextantError(
                                f"filter column {name!r} row {row_idx}: Set "
                                f"element cannot be None (use None for the "
                                f"whole row to mark NULL)")
                        if isinstance(s, str):
                            enc_row.append(s.encode("utf-8"))
                        elif isinstance(s, (bytes, bytearray, memoryview)):
                            enc_row.append(bytes(s))
                        else:
                            raise SextantError(
                                f"filter column {name!r} row {row_idx}: Set "
                                f"element must be str or bytes, got "
                                f"{type(s).__name__}")
                    encoded_rows.append(enc_row)
                self.data = encoded_rows
                return
            self.type = COL_STRING
            if any(v is None for v in data):
                self.nulls = np.fromiter(
                    (v is None for v in data), dtype=np.uint8,
                    count=len(data))
                data = [v if v is not None else "" for v in data]
            self.data = [s.encode("utf-8") if isinstance(s, str) else bytes(s)
                         for s in data]
            return
        raise SextantError(
            f"filter column {name!r}: expected a numpy array, list of str "
            f"(String column) or list of lists of str (Set column), got "
            f"{type(data).__name__}")

    def chunk(self, lo: int, hi: int):
        """ctypes value pointer for rows [lo, hi), plus keepalive list.
        None means no data for this chunk (all-NULL column)."""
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


def _unpack_col(col):
    """Unpack a build filter_cols entry into (data, explicit_nullable).
    Accepts either raw column data or a (data, nullable) 2-tuple."""
    if (isinstance(col, tuple) and len(col) == 2
            and isinstance(col[1], (bool, int))):
        return col[0], bool(col[1])
    return col, None


def _validate_build_inputs(n: int, filter_cols, payload) -> None:
    """Validate filter_cols and payload row counts against n."""
    if filter_cols:
        for name, col in filter_cols.items():
            data, _ = _unpack_col(col)
            ln = len(data) if hasattr(data, "__len__") else None
            if ln is not None and ln != n:
                raise SextantError(
                    f"filter column {name!r} has {ln} rows, "
                    f"expected {n}")
    if payload is not None and len(payload) != n:
        raise SextantError(f"payload has {len(payload)} rows, "
                           f"expected {n}")


def _build_tree(out_path: str, vectors: np.ndarray,
                filter_cols: Optional[Dict[str, object]],
                payload: Optional[Sequence], opts: Optional[BuildOptions],
                total_rows: int) -> None:
    """Stream `vectors` through sextant_build_begin/push_validity/finish."""
    bopts = _core.default_build_opts()
    if opts is not None:
        bopts = opts._apply(bopts)
    specs: List[_ColSpec] = []
    nullable: Dict[str, bool] = {}
    for k, v in (filter_cols or {}).items():
        data, explicit_nullable = _unpack_col(v)
        sp = _ColSpec(k, data)
        if sp.data is None:
            if explicit_nullable is False:
                raise SextantError(
                    f"filter column {k!r}: None data means all-NULL and "
                    f"cannot be combined with nullable=False")
            nullable[k] = True
        elif sp.nulls is not None:
            if explicit_nullable is False:
                raise SextantError(
                    f"filter column {k!r}: contains None rows and cannot "
                    f"be combined with nullable=False")
            nullable[k] = True
        else:
            nullable[k] = bool(explicit_nullable)
        specs.append(sp)
    defs = (SextantFilterColDef * max(len(specs), 1))()
    keep_defs: list = [defs]
    for i, sp in enumerate(specs):
        defs[i].name = sp.name.encode("utf-8")
        defs[i].type = sp.type
        defs[i].nullable = 1 if nullable.get(sp.name) else 0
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
            n_chunk = hi - lo
            chunk = np.ascontiguousarray(vectors[lo:hi])
            keep: list = [chunk]
            fv = None
            fn = None
            has_chunk_nulls = False
            if specs:
                fv = (ctypes.c_void_p * len(specs))()
                fn_arr = (ctypes.POINTER(ctypes.c_uint8) * len(specs))()
                keep.extend((fv, fn_arr))
                for i, sp in enumerate(specs):
                    ptr, k = sp.chunk(lo, hi)
                    fv[i] = ptr
                    keep.extend(k)
                    if sp.data is None:
                        nbuf = np.ones(n_chunk, dtype=np.uint8)
                        keep.append(nbuf)
                        fn_arr[i] = nbuf.ctypes.data_as(
                            ctypes.POINTER(ctypes.c_uint8))
                        has_chunk_nulls = True
                    elif sp.nulls is not None:
                        nbuf = np.ascontiguousarray(
                            sp.nulls[lo:hi], dtype=np.uint8)
                        if nbuf.any():
                            keep.append(nbuf)
                            fn_arr[i] = nbuf.ctypes.data_as(
                                ctypes.POINTER(ctypes.c_uint8))
                            has_chunk_nulls = True
                if has_chunk_nulls:
                    fn = fn_arr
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
                ret = _core.f_build_push_validity(
                    builder, vptr, n_chunk,
                    fv if fv is not None else None,
                    fn, po, pd, err, len(err))
                check(ret, err, f"sextant_build_push_validity(rows {lo}..{hi})")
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
    """faiss-like handle over a built Sextant tree (direct I/O; never
    mmapped).

    Thread-safety: ``search``/``fetch_*`` are safe to call concurrently from
    multiple threads on an open handle (search is const on the engine side).
    ``build``/``rebuild``/``close`` are NOT thread-safe — synchronize them
    yourself.

    Mutation (``insert``/``delete``/``vacuum``) needs ``open(...,
    writable=True)`` and is single-writer: one mutation at a time, and no
    search or other mutation on the handle until the call returns. For
    bulk changes, ``rebuild()`` from the full dataset (streaming
    push-builder, bounded RAM; ~30 s for 2.9M x 768 on the reference box).
    """

    def __init__(self, handle, path: str, *, writable: bool = False,
                 leaf_cache_bytes: int = 0, plane_cache_bytes: int = 0,
                 has_payload: Optional[bool] = None):
        self._h = handle
        self._path = path
        self._writable = bool(writable)
        self._leaf_cache_bytes = leaf_cache_bytes
        self._plane_cache_bytes = plane_cache_bytes
        # True/False when known from build()/rebuild(); None when opened from
        # disk (the C ABI does not expose has_payload directly).
        self._has_payload: Optional[bool] = has_payload
        # Live schedulers (weakrefs): the index must outlive them, so
        # close()/rebuild() stop them before dropping the engine handle.
        self._schedulers: List["weakref.ref"] = []

    # -- lifecycle ----------------------------------------------------------

    @classmethod
    def build(cls, vectors, *, filter_cols=None, payload=None, opts=None,
              path: Optional[str] = None) -> "SextantIndex":
        """Build an index from an (n, dim) float32 array-like, streaming in
        chunks through the engine's push-builder. Returns an OPEN index.

        filter_cols: dict name -> column data (or ``(data, nullable)`` tuple).
        numpy int32/int64/float32/uint8(bool) arrays map to numeric/bool
        columns; a list/tuple of str is a String column; a list of
        list/tuple/set of str is a Set column; ``None`` declares a nullable
        String column whose rows are all NULL. A ``None`` row in a String/Set
        list also marks that row NULL and declares the column nullable.
        Passing ``nullable=False`` together with ``None`` data or ``None``
        rows raises :class:`SextantError`.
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
        _validate_build_inputs(n, filter_cols, payload)
        _build_tree(path, vecs, filter_cols, payload, opts, n)
        idx = cls.open(path)
        idx._has_payload = payload is not None
        return idx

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
        return cls(h, p, writable=writable,
                   leaf_cache_bytes=leaf_cache_bytes,
                   plane_cache_bytes=plane_cache_bytes)

    # -- mutation (single-writer; needs writable=True at open) ------------

    def insert(self, vectors, *, filter_cols=None,
               filter_nulls=None) -> None:
        """Insert an (n, dim) float32 array-like into a WRITABLE index.
        Row ids are assigned sequentially from the current count. Leaves
        exceeding 2×leaf_capacity are split. Single-writer: no concurrent
        mutation on the same handle; let the call return before the next
        search.

        ``filter_cols``: dict of filter-column values, same shapes as
        :meth:`build`'s ``filter_cols`` (numpy arrays for int32/int64/
        float32/uint8 columns, list[str] for String, list of lists/sets
        of str for Set). Each column holds exactly ``n`` rows. A None
        entry in a String/Set list marks that row NULL. Required (non-
        empty) when the index has filter columns; must be omitted
        otherwise. Filter values may lie OUTSIDE the build-time value
        ranges — per-leaf summaries are recomputed exactly at insert.

        ``filter_nulls``: optional dict name -> uint8 array (1 = NULL)
        for numpy-backed (fixed-width) columns; String/Set columns take
        NULLs via None entries. Ignored for non-nullable columns."""
        self._require_open()
        vecs = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise SextantError(f"insert vectors must be (n, {self.dim})")
        n = vecs.shape[0]
        err = errbuf()
        if filter_cols:
            specs = [_ColSpec(k, v) for k, v in filter_cols.items()]
            if len(specs) != len(self.columns):
                raise SextantError(
                    f"insert filter_cols must name all {len(self.columns)} "
                    f"filter columns ({', '.join(sorted(self.columns))}), "
                    f"got {len(specs)}")
            fv = (ctypes.c_void_p * len(specs))()
            keep: list = [fv]
            null_masks: list = []
            fn = (ctypes.c_void_p * len(specs))()
            keep.append(fn)
            for i, sp in enumerate(specs):
                mask = sp.nulls
                override = (filter_nulls or {}).get(sp.name)
                if override is not None:
                    mask = np.ascontiguousarray(
                        np.asarray(override, dtype=np.uint8).reshape(-1))
                if mask is not None and len(mask) != n:
                    raise SextantError(
                        f"filter column {sp.name!r}: null mask must hold "
                        f"exactly n rows")
                ptr, k = sp.chunk(0, n)
                fv[i] = ptr
                keep.extend(k)
                if mask is not None and mask.any():
                    buf = np.ascontiguousarray(mask, dtype=np.uint8)
                    keep.append(buf)
                    null_masks.append(buf)
                    fn[i] = ctypes.cast(buf.ctypes.data_as(
                        ctypes.c_void_p), ctypes.c_void_p)
            try:
                _core.check(_core.f_insert_batch_filtered(
                    self._h, vecs.ctypes.data_as(
                        ctypes.POINTER(ctypes.c_float)), n,
                    fv, fn, err, len(err)), err, "insert")
            finally:
                del keep
            return
        _core.check(_core.f_insert_batch(self._h, vecs.ctypes.data_as(
            ctypes.POINTER(ctypes.c_float)), n,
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
            self._stop_schedulers()
            _core.f_close_index(self._h)
            self._h = None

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
        fetch_vector/fetch_payload address rows directly by row_id — no
        search-side location state is kept."""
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
        try:
            err = errbuf()
            n = check(_core.f_search_filtered(
                self._h, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(s), preds, npred, rids, dists,
                k, err, len(err)), err, "search")
        finally:
            del keep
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

    def fetch_payload(self, row_id: int) -> bytes:
        """Exact payload blob for an exact row_id (any live row, not just
        results of the last search). Two-call pattern: capacity-0 call
        returns the full size, then the buffer call copies it. Returns
        ``b""`` for a live row with an empty payload or on a payload-less
        index; raises :class:`SextantError` when ``row_id`` is not a live
        row (deleted or out of range)."""
        self._require_open()
        try:
            rid = int(row_id)
        except (TypeError, ValueError) as exc:
            raise SextantError(
                f"fetch_payload: invalid row_id {row_id!r}") from exc
        if rid < 0:
            raise SextantError(
                f"fetch_payload(row {rid}) failed: negative row_id")
        err = errbuf()
        size = check(_core.f_fetch_payload_row(
            self._h, rid, None, 0, err, len(err)),
            err, f"fetch_payload(row {rid})")
        if size == 0:
            # sextant_fetch_payload_row returns 0 both for a live row with
            # no/empty payload and for a missing/deleted row. Probe via
            # fetch_vector_row to distinguish them (same leaf-table lookup
            # cost as the 2nd payload call on non-empty blobs).
            probe = np.empty(self.dim, dtype=np.float32)
            perr = errbuf()
            check(_core.f_fetch_vector_row(
                self._h, rid,
                probe.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                perr, len(perr)), perr, f"fetch_payload(row {rid})")
            return b""
        buf = ctypes.create_string_buffer(size)
        got = check(_core.f_fetch_payload_row(
            self._h, rid, buf, size, err, len(err)),
            err, f"fetch_payload(row {rid})")
        return buf.raw[:got]

    def fetch_vector(self, row_id: int) -> np.ndarray:
        """Decoded stored vector (dim float32) for an exact row_id. Stored
        codes are lossy (~1e-2 relative error vs the original)."""
        self._require_open()
        out = np.empty(self.dim, dtype=np.float32)
        err = errbuf()
        check(_core.f_fetch_vector_row(
            self._h, int(row_id),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            err, len(err)), err, f"fetch_vector(row {row_id})")
        return out

    # -- rebuild ------------------------------------------------------------------

    def _detect_has_payload(self) -> bool:
        """Return whether this index carries payloads (exact for build/rebuild
        handles; best-effort row-0 probe for handles opened from disk because
        the C ABI does not expose has_payload)."""
        if self._has_payload is not None:
            return self._has_payload
        if self.count == 0:
            return False
        return _core.f_fetch_payload_row(self._h, 0, None, 0, None, 0) > 0

    def rebuild(self, vectors, *, filter_cols=None, payload=None,
                opts=None) -> None:
        """Rebuild the index from the caller-supplied FULL dataset:
        streams through the push-builder into a sibling temp path, opens
        the new tree in the same mode (read-only or writable) as the
        current handle, then atomically swaps the handle (old file stays
        on disk, untouched). On failure the old handle stays open. Not
        thread-safe.

        Schema safety: omitting ``filter_cols`` (``None``) on an index
        with filter columns, or omitting ``payload`` (``None``) on a
        payload-bearing index, raises :class:`SextantError`. Pass
        ``filter_cols={}`` to explicitly drop filter columns."""
        self._require_open()
        vecs = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise SextantError(f"rebuild vectors must be (n, {self.dim})")
        existing_cols = self.columns
        missing_cols = bool(existing_cols) and filter_cols is None
        missing_payload = self._detect_has_payload() and payload is None
        if missing_cols and missing_payload:
            cols_str = ", ".join(sorted(existing_cols))
            raise SextantError(
                f"rebuild() requires filter_cols ({cols_str}) and payload "
                f"for this index (pass filter_cols={{}} to drop filter "
                f"columns)")
        if missing_cols:
            cols_str = ", ".join(sorted(existing_cols))
            raise SextantError(
                f"rebuild() on an index with filter columns ({cols_str}) "
                f"requires filter_cols (pass filter_cols={{}} to drop them)")
        if missing_payload:
            raise SextantError(
                "rebuild() on a payload-bearing index requires payload")
        _validate_build_inputs(vecs.shape[0], filter_cols, payload)
        d = Path(self._path).parent
        new_dir = tempfile.mkdtemp(prefix="sextant-rebuild-", dir=d)
        new_path = str(Path(new_dir) / "index.tree")
        try:
            _build_tree(new_path, vecs, filter_cols, payload, opts,
                        vecs.shape[0])
            new_idx = self.open(
                new_path,
                leaf_cache_bytes=self._leaf_cache_bytes,
                plane_cache_bytes=self._plane_cache_bytes,
                writable=self._writable)  # open before closing old
        except BaseException:
            shutil.rmtree(new_dir, ignore_errors=True)
            raise
        self._stop_schedulers()  # they point at the old handle
        old = self._h
        self._h = new_idx._h
        self._path = new_path
        self._has_payload = payload is not None
        new_idx._h = None  # this wrapper must not close the adopted handle
        _core.f_close_index(old)

    # -- scheduler ---------------------------------------------------------------

    def scheduler(self, *, opts: Optional[SearchOptions] = None,
                  window_max_us: int = 0, idle_close_us: int = 0,
                  max_window_queries: int = 0, result_cache_entries: int = 0,
                  search_threads: int = 0, max_inflight_windows: int = 0
                  ) -> "Scheduler":
        """Create a request scheduler on this index (sweeper starts
        immediately). Use as a context manager, or call ``stop()``.

        opts: base SearchOptions inherited by every submit (do not set
        k). window_max_us (0 = 100 ms): deadline bound for queueing;
        idle_close_us (0 = 200 us): close a window after this lull;
        max_window_queries (0 = 4096): size close; result_cache_entries
        (0 = off): exact-repeat result cache; search_threads (0 = 1):
        threads per window sweep; max_inflight_windows (0 = default 2).

        The index must outlive the scheduler (close()/rebuild() stop
        live schedulers first); stop() frees it."""
        from .scheduler import Scheduler  # avoid an import cycle
        return Scheduler(self, opts, window_max_us=window_max_us,
                         idle_close_us=idle_close_us,
                         max_window_queries=max_window_queries,
                         result_cache_entries=result_cache_entries,
                         search_threads=search_threads,
                         max_inflight_windows=max_inflight_windows)

    def _register_scheduler(self, sched) -> None:
        self._schedulers.append(weakref.ref(sched))

    def _unregister_scheduler(self, sched) -> None:
        self._schedulers = [r for r in self._schedulers if r() is not sched]

    def _stop_schedulers(self) -> None:
        for r in list(self._schedulers):
            s = r()
            if s is not None:
                s.stop()
        self._schedulers = []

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
