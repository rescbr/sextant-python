"""faiss-friendly predicate builder for filtered search.

Example::

    from sextant_python import Filter
    where = [Filter("lang") == "ja", Filter("year") >= 2020]
    hits = idx.search(q, k=10, where=where)

A :class:`Filter` names a filter column; the overloaded comparison
operators and helpers derive new predicate Filters. Filters are immutable
value objects.
"""
from __future__ import annotations

import ctypes
from typing import Iterable, List, Sequence, Tuple, Union

from ._core import (SextantPredicate, PRED_EQ, PRED_NEQ, PRED_LT, PRED_LE,
                    PRED_GT, PRED_GE, PRED_BETWEEN, PRED_PREFIX, PRED_IN,
                    PRED_NOT_IN, PRED_CONTAINS, PRED_CONTAINS_ANY,
                    PRED_CONTAINS_ALL, PRED_GEO_RADIUS, PRED_GEO_BOX,
                    PRED_IS_NULL, PRED_IS_NOT_NULL)

__all__ = ["Filter"]

StrLike = Union[str, bytes]


def _b(s: StrLike) -> bytes:
    if isinstance(s, str):
        return s.encode("utf-8")
    if isinstance(s, bytes):
        return s
    raise TypeError(f"expected str or bytes, got {type(s).__name__}")


class Filter:
    """Predicate on a named filter column. Combine several Filters as a
    conjunction by passing a list to ``SextantIndex.search(where=...)``."""

    __slots__ = ("column", "_op", "_args")

    def __init__(self, column: str, _op: int = -1, _args: tuple = ()):
        if not isinstance(column, str) or not column:
            raise ValueError("Filter column must be a non-empty string")
        self.column = column
        self._op = _op
        self._args = _args

    # -- derived predicate constructors ------------------------------------

    def _derive(self, op: int, args: tuple) -> "Filter":
        return Filter(self.column, op, args)

    def __eq__(self, other) -> "Filter":
        if isinstance(other, (str, bytes)):
            return self._derive(PRED_EQ, (_b(other),))
        if isinstance(other, bool):
            return self._derive(PRED_EQ, (float(other),))
        if isinstance(other, (int, float)):
            return self._derive(PRED_EQ, (float(other),))
        return NotImplemented

    def __ne__(self, other) -> "Filter":
        if isinstance(other, (str, bytes)):
            return self._derive(PRED_NEQ, (_b(other),))
        if isinstance(other, bool):
            return self._derive(PRED_NEQ, (float(other),))
        if isinstance(other, (int, float)):
            return self._derive(PRED_NEQ, (float(other),))
        return NotImplemented

    def __lt__(self, other) -> "Filter":
        if isinstance(other, (int, float)):
            return self._derive(PRED_LT, (float(other),))
        return NotImplemented

    def __le__(self, other) -> "Filter":
        if isinstance(other, (int, float)):
            return self._derive(PRED_LE, (float(other),))
        return NotImplemented

    def __gt__(self, other) -> "Filter":
        if isinstance(other, (int, float)):
            return self._derive(PRED_GT, (float(other),))
        return NotImplemented

    def __ge__(self, other) -> "Filter":
        if isinstance(other, (int, float)):
            return self._derive(PRED_GE, (float(other),))
        return NotImplemented

    # -- helper predicates --------------------------------------------------

    def between(self, lo, hi) -> "Filter":
        """Inclusive numeric range: lo <= x <= hi."""
        return self._derive(PRED_BETWEEN, (float(lo), float(hi)))

    def prefix(self, s: StrLike) -> "Filter":
        """str_value is a prefix of the column value (string columns)."""
        return self._derive(PRED_PREFIX, (_b(s),))

    def in_(self, values: Sequence) -> "Filter":
        """x in values (strings; numeric columns compare via strings)."""
        return self._derive(PRED_IN, (tuple(_b(v) for v in values),))

    def not_in(self, values: Sequence) -> "Filter":
        return self._derive(PRED_NOT_IN, (tuple(_b(v) for v in values),))

    def contains(self, s: StrLike) -> "Filter":
        """Set column contains the element s."""
        return self._derive(PRED_CONTAINS, (_b(s),))

    def contains_any(self, values: Sequence) -> "Filter":
        return self._derive(PRED_CONTAINS_ANY,
                            (tuple(_b(v) for v in values),))

    def contains_all(self, values: Sequence) -> "Filter":
        return self._derive(PRED_CONTAINS_ALL,
                            (tuple(_b(v) for v in values),))

    def geo_radius(self, lng_col: str, lat: float, lng: float,
                   radius_km: float) -> "Filter":
        """Haversine distance from (lat, lng) <= radius_km. ``self.column``
        is the latitude column, ``lng_col`` the longitude column."""
        return self._derive(PRED_GEO_RADIUS, (lng_col, float(lat),
                                              float(lng), float(radius_km)))

    def geo_box(self, lng_col: str, min_lat: float, min_lng: float,
                max_lat: float, max_lng: float) -> "Filter":
        return self._derive(PRED_GEO_BOX,
                            (lng_col, float(min_lat), float(min_lng),
                             float(max_lat), float(max_lng)))

    def is_null(self) -> "Filter":
        return self._derive(PRED_IS_NULL, ())

    def is_not_null(self) -> "Filter":
        return self._derive(PRED_IS_NOT_NULL, ())

    # -- lowering to ctypes ---------------------------------------------------

    def _to_predicate(self) -> Tuple[SextantPredicate, list]:
        """Return (ctypes predicate, keepalive). The keepalive list MUST be
        held by the caller for the duration of the C call — it pins every
        bytes buffer the predicate points into (premature GC = dangling
        pointers = segfault)."""
        p = SextantPredicate()
        p.column = self.column.encode("utf-8")  # ctypes keeps the bytes ref
        keep: list = [p.column]
        p.op = self._op
        if self._op < 0:
            from .errors import SextantError
            raise SextantError(
                f"bare Filter({self.column!r}) is not a predicate; use a "
                "comparison operator or a helper like .between()")

        strs: tuple = ()
        nums: tuple = ()
        strs_tail: tuple = ()  # second string slot usage varies per op
        args = self._args
        op = self._op

        if op in (PRED_EQ, PRED_NEQ) and args and isinstance(args[0], bytes):
            strs = (args[0],)
        elif op in (PRED_EQ, PRED_NEQ):
            nums = (args[0],)
        elif op in (PRED_LT, PRED_LE, PRED_GT, PRED_GE):
            nums = args
        elif op == PRED_BETWEEN:
            nums = args
        elif op == PRED_PREFIX:
            strs = args
        elif op in (PRED_IN, PRED_NOT_IN, PRED_CONTAINS_ANY, PRED_CONTAINS_ALL):
            strs_tail = args[0]
        elif op == PRED_CONTAINS:
            strs = args
        elif op == PRED_GEO_RADIUS:
            lng_col, lat, lng, radius = args
            p.geo_lng_column = lng_col.encode("utf-8")
            keep.append(p.geo_lng_column)
            p.value = lat
            p.value2 = lng
            p.radius_km = radius
        elif op == PRED_GEO_BOX:
            lng_col, min_lat, min_lng, max_lat, max_lng = args
            p.geo_lng_column = lng_col.encode("utf-8")
            keep.append(p.geo_lng_column)
            p.value, p.value2 = min_lat, min_lng
            p.value3, p.value4 = max_lat, max_lng
        elif op in (PRED_IS_NULL, PRED_IS_NOT_NULL):
            pass
        else:  # pragma: no cover - defensive
            from .errors import SextantError
            raise SextantError(f"unhandled predicate op {op}")

        if nums:
            vals = [float(x) for x in nums]
            p.value = vals[0]
            if len(vals) > 1:
                p.value2 = vals[1]
        if strs:
            p.str_value = strs[0]
            keep.append(p.str_value)
        if strs_tail:
            items = list(strs_tail)
            if not items:
                from .errors import SextantError
                raise SextantError(
                    f"{self.column!r} list predicate needs a non-empty list")
            n = len(items)
            joined = b"".join(items)
            keep.append(joined)
            buf = ctypes.c_char_p(joined)  # pins the bytes object
            keep.append(buf)
            base = ctypes.cast(buf, ctypes.c_void_p).value
            ptr_arr = (ctypes.c_char_p * n)(
                *[ctypes.cast(base + o, ctypes.c_char_p) for o in
                  _prefix_offsets(items)])
            keep.append(ptr_arr)
            lens = (ctypes.c_uint32 * n)(*[len(it) for it in items])
            keep.append(lens)
            p.values = ptr_arr
            p.value_lengths = lens
            p.n_values = n
        return p, keep

    def __repr__(self) -> str:
        return f"Filter({self.column!r}, op={self._op}, args={self._args!r})"


def _prefix_offsets(items: Sequence[bytes]) -> List[int]:
    offs, off = [], 0
    for it in items:
        offs.append(off)
        off += len(it)
    return offs


def to_predicates(filters: Iterable[Filter]):
    """Lower a conjunction of Filters to (array, n, keepalive)."""
    preds = list(filters)
    if not preds:
        return None, 0, []
    arr = (SextantPredicate * len(preds))()
    keep: List[object] = [arr]
    for i, f in enumerate(preds):
        p, k = f._to_predicate()
        arr[i] = p
        keep.extend(k)
    return arr, len(preds), keep
