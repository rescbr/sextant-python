"""ctypes bindings over libsextant_c.so (sextant_c.h ABI).

Struct layouts are transcribed field-for-field from
sextant-engine/include/sextant/sextant_c.h (C default packing; ctypes
Structure replicates the natural alignment/padding, so field order and
types are all that matter).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path

from .errors import SextantError

__all__ = ["lib", "SextantBuildOpts", "SextantSearchOpts", "SextantPredicate",
           "SextantFilterColDef", "SextantStrValues", "SextantSetValues",
           "SextantSchedulerConfig", "SextantSchedulerStats",
           "default_build_opts", "default_search_opts", "ERR_BUF",
           "check", "errbuf"]

# Bound engine functions (see sextant_c.h): default_*_opts, open/close,
# index_*, build_begin/push/push_validity/finish/abort, insert/delete/
# vacuum, search/_filtered/search2/search_batch, fetch_payload_row/
# fetch_vector_row, scan_pool_*, scheduler_create/submit/stats/stop.
# Deliberately NOT bound: the legacy leaf_ptr-form sextant_fetch_payload /
# sextant_fetch_vector and the one-shot file builders sextant_build_fbin /
# sextant_build_mem (the push-builder covers them).

# ---------------------------------------------------------------------------
# Structures (field order == header order; ABI tail-append safe: old libs
# reading our larger structs only see the prefix we actually set... but we
# always pass pointer-to-struct, and the engine copies what it knows).
# ---------------------------------------------------------------------------


class SextantBuildOpts(ctypes.Structure):
    _fields_ = [
        ("quantizer", ctypes.c_char_p),
        ("pq_m", ctypes.c_uint32),
        ("k_root", ctypes.c_uint32),
        ("leaf_capacity", ctypes.c_uint32),
        ("pca_dims", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
        ("max_lloyd_passes", ctypes.c_uint32),
        ("metric", ctypes.c_int),
        ("adaptive_probe_gap", ctypes.c_float),
        ("plane_attach", ctypes.c_int),
        ("plane_rank", ctypes.c_uint32),
        ("staging_bytes", ctypes.c_uint64),
        ("metrics_path", ctypes.c_char_p),
        ("cardinality", ctypes.c_char_p),
        ("stage_budget_mb", ctypes.c_uint64),
    ]


class SextantSearchOpts(ctypes.Structure):
    _fields_ = [
        ("k", ctypes.c_uint32),
        ("n_probe", ctypes.c_uint32),
        ("n_probe_ln", ctypes.c_uint32),
        ("fastscan_W", ctypes.c_uint32),
        ("adaptive_probe_gap", ctypes.c_float),
        ("rerank", ctypes.c_int),
        ("adaptive_w_gap", ctypes.c_float),
        ("search_threads", ctypes.c_uint32),
        ("int8_scan", ctypes.c_int),
        ("exhaustive", ctypes.c_int),
        ("exact_rerank_base", ctypes.POINTER(ctypes.c_float)),
        ("probe_fraction", ctypes.c_float),
        ("plane_pre_prune", ctypes.c_float),
    ]


class SextantPredicate(ctypes.Structure):
    _fields_ = [
        ("column", ctypes.c_char_p),
        ("op", ctypes.c_int),
        ("value", ctypes.c_double),
        ("value2", ctypes.c_double),
        ("str_value", ctypes.c_char_p),
        ("values", ctypes.POINTER(ctypes.c_char_p)),
        ("value_lengths", ctypes.POINTER(ctypes.c_uint32)),
        ("n_values", ctypes.c_uint32),
        ("geo_lng_column", ctypes.c_char_p),
        ("radius_km", ctypes.c_double),
        ("value3", ctypes.c_double),
        ("value4", ctypes.c_double),
    ]


class SextantFilterColDef(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("type", ctypes.c_int),
        ("nullable", ctypes.c_int),
    ]


class SextantStrValues(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_char_p)),
        ("lengths", ctypes.POINTER(ctypes.c_uint32)),
    ]


class SextantSetValues(ctypes.Structure):
    _fields_ = [
        ("counts", ctypes.POINTER(ctypes.c_uint32)),
        ("offsets", ctypes.POINTER(ctypes.c_uint32)),
        ("elem_data", ctypes.POINTER(ctypes.c_char_p)),
        ("elem_lengths", ctypes.POINTER(ctypes.c_uint32)),
    ]


class SextantSchedulerConfig(ctypes.Structure):
    _fields_ = [
        ("base", ctypes.POINTER(SextantSearchOpts)),  # NULL = defaults
        ("window_max_us", ctypes.c_uint64),      # 0 = 100 ms
        ("idle_close_us", ctypes.c_uint64),       # 0 = 200 us
        ("max_window_queries", ctypes.c_uint32),  # 0 = 4096
        ("result_cache_entries", ctypes.c_uint32),  # 0 = off
        ("search_threads", ctypes.c_uint32),      # 0 = 1
        ("max_inflight_windows", ctypes.c_uint32),  # 0 = default 2
    ]


class SextantSchedulerStats(ctypes.Structure):
    """Delta snapshot; the engine resets its counters on every read."""
    _fields_ = [
        ("windows", ctypes.c_uint64),
        ("queries", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
        ("sweep_ns", ctypes.c_uint64),
        ("peak_inflight", ctypes.c_uint32),
        # tail-appended
        ("delay_p50_ns", ctypes.c_uint64),
        ("delay_p99_ns", ctypes.c_uint64),
    ]


# SEXTANT_PRED_* enum values (ABI-fixed).
PRED_EQ, PRED_NEQ, PRED_LT, PRED_LE, PRED_GT, PRED_GE = range(6)
PRED_BETWEEN, PRED_PREFIX, PRED_IN, PRED_NOT_IN = 6, 7, 8, 9
PRED_CONTAINS, PRED_CONTAINS_ANY, PRED_CONTAINS_ALL = 10, 11, 12
PRED_GEO_RADIUS, PRED_GEO_BOX, PRED_IS_NULL, PRED_IS_NOT_NULL = 13, 14, 15, 16

# SEXTANT_COL_* enum values.
COL_INT32, COL_INT64, COL_FLOAT, COL_STRING, COL_SET, COL_BOOL = range(6)

METRIC_L2SQ, METRIC_IP = 0, 1

_ERR_LEN = 1024


def errbuf() -> ctypes.Array:
    """Fresh error-message buffer for int-returning engine calls."""
    return ctypes.create_string_buffer(_ERR_LEN)


def check(ret: int, buf: ctypes.Array, what: str) -> int:
    """Raise SextantError on negative C return; pass through otherwise."""
    if ret < 0:
        msg = bytes(buf).split(b"\x00", 1)[0].decode("utf-8", "replace")
        raise SextantError(f"{what} failed (code {ret}): {msg}")
    return ret


# ---------------------------------------------------------------------------
# Library loading
# ---------------------------------------------------------------------------

def _candidate_paths() -> list[str]:
    cands = []
    env = os.environ.get("SEXTANT_LIB")
    if env:
        cands.append(("SEXTANT_LIB", env))
    bundled = Path(__file__).resolve().parent / "lib" / "libsextant_c.so"
    cands.append(("bundled", str(bundled)))
    return cands


def _load() -> ctypes.CDLL:
    attempts: list[str] = []
    for how, path in _candidate_paths():
        try:
            return ctypes.CDLL(path)
        except OSError as exc:
            attempts.append(f"  [{how}] {path}: {exc}")
    found = ctypes.util.find_library("sextant_c") or ctypes.util.find_library("sextant")
    if found:
        try:
            return ctypes.CDLL(found)
        except OSError as exc:
            attempts.append(f"  [find_library] {found}: {exc}")
    else:
        attempts.append("  [find_library] no libsextant_c found on system")
    raise SextantError(
        "could not load the sextant engine library. Tried:\n"
        + "\n".join(attempts)
        + "\nSet SEXTANT_LIB to the full path of libsextant_c.so "
          "(build it from the sextant-engine repo, e.g. "
          "build-capi/libsextant_c.so)."
    )


lib = _load()

# int-returning helpers keep default restype (c_int); set explicit restypes
# where they differ.


def _fn(name, restype, argtypes):
    f = getattr(lib, name)
    f.restype = restype
    f.argtypes = argtypes
    return f


_void_p = ctypes.c_void_p
_c = ctypes.c_char_p
_p = ctypes.POINTER

B = SextantBuildOpts
S = SextantSearchOpts

f_default_build_opts = _fn("sextant_default_build_opts", B, [])
f_default_search_opts = _fn("sextant_default_search_opts", S, [])

f_open_index = _fn("sextant_open_index", _void_p,
                   [_c, ctypes.c_uint64, ctypes.c_uint64, _c, ctypes.c_size_t])
f_open_index_rw = _fn("sextant_open_index_rw", _void_p,
                      [_c, _c, ctypes.c_size_t])
f_close_index = _fn("sextant_close_index", None, [_void_p])

# Mutation (single-writer; requires sextant_open_index_rw handles).
f_insert_batch = _fn("sextant_insert_batch", ctypes.c_int,
                     [_void_p, _p(ctypes.c_float), ctypes.c_uint32,
                      _c, ctypes.c_size_t])
f_insert_batch_filtered = _fn("sextant_insert_batch_filtered",
                              ctypes.c_int,
                              [_void_p, _p(ctypes.c_float), ctypes.c_uint32,
                               ctypes.POINTER(ctypes.c_void_p),
                               ctypes.POINTER(ctypes.c_void_p),
                               _c, ctypes.c_size_t])
f_delete_batch = _fn("sextant_delete_batch", ctypes.c_int,
                     [_void_p, _p(ctypes.c_uint64), ctypes.c_uint32,
                      _c, ctypes.c_size_t])
f_vacuum = _fn("sextant_vacuum", ctypes.c_int,
               [_void_p, _c, ctypes.c_size_t])

f_index_dim = _fn("sextant_index_dim", ctypes.c_uint32, [_void_p])
f_index_uuid = _fn("sextant_index_uuid", ctypes.c_int32,
                   [_void_p, _c, ctypes.c_size_t])
f_index_count = _fn("sextant_index_count", ctypes.c_uint64, [_void_p])
f_index_code_size = _fn("sextant_index_code_size", ctypes.c_uint32, [_void_p])
f_index_metric = _fn("sextant_index_metric", ctypes.c_int, [_void_p])
f_index_filter_col_count = _fn("sextant_index_filter_col_count",
                               ctypes.c_uint32, [_void_p])
f_index_filter_col = _fn("sextant_index_filter_col", ctypes.c_int32,
                         [_void_p, ctypes.c_uint32, _c, ctypes.c_size_t,
                          _p(ctypes.c_int), _p(ctypes.c_int)])

f_search = _fn("sextant_search", ctypes.c_int32,
               [_void_p, _p(ctypes.c_float), _p(S),
                _p(ctypes.c_uint64), _p(ctypes.c_float), ctypes.c_uint32,
                _c, ctypes.c_size_t])
f_search_filtered = _fn("sextant_search_filtered", ctypes.c_int32,
                        [_void_p, _p(ctypes.c_float), _p(S), _p(SextantPredicate),
                         ctypes.c_uint32, _p(ctypes.c_uint64),
                         _p(ctypes.c_float), ctypes.c_uint32,
                         _c, ctypes.c_size_t])
f_search2 = _fn("sextant_search2", ctypes.c_int32,
                [_void_p, _p(ctypes.c_float), _p(S), _p(SextantPredicate),
                 ctypes.c_uint32, _p(ctypes.c_uint64), _p(ctypes.c_float),
                 _p(_void_p), _p(ctypes.c_uint32), ctypes.c_uint32,
                 _c, ctypes.c_size_t])
f_search_batch = _fn("sextant_search_batch", ctypes.c_int,
                     [_void_p, _p(ctypes.c_float), ctypes.c_uint32, _p(S),
                      _p(SextantPredicate), ctypes.c_uint32,
                      _p(ctypes.c_uint64), _p(ctypes.c_float),
                      ctypes.c_uint32, _p(ctypes.c_uint32),
                      _c, ctypes.c_size_t])

f_fetch_payload_row = _fn("sextant_fetch_payload_row", ctypes.c_int64,
                          [_void_p, ctypes.c_uint64, _void_p,
                           ctypes.c_uint32, _c, ctypes.c_size_t])
f_fetch_vector_row = _fn("sextant_fetch_vector_row", ctypes.c_int,
                         [_void_p, ctypes.c_uint64, _p(ctypes.c_float),
                          _c, ctypes.c_size_t])

f_scheduler_create = _fn("sextant_scheduler_create", _void_p,
                           [_void_p, _p(SextantSchedulerConfig), _c,
                            ctypes.c_size_t])
f_scheduler_submit = _fn("sextant_scheduler_submit", ctypes.c_int32,
                         [_void_p, _p(ctypes.c_float), ctypes.c_uint32,
                          _p(SextantPredicate), ctypes.c_uint32,
                          ctypes.c_uint64, ctypes.c_float,
                          _p(ctypes.c_uint64), _p(ctypes.c_float),
                          ctypes.c_uint32, _c, ctypes.c_size_t])
f_scheduler_stats = _fn("sextant_scheduler_stats", ctypes.c_int,
                       [_void_p, _p(SextantSchedulerStats)])
# stop() FREES the handle: dead afterwards.
f_scheduler_stop = _fn("sextant_scheduler_stop", None, [_void_p])

f_scan_pool_set_threads = _fn("sextant_scan_pool_set_threads",
                              ctypes.c_uint32, [ctypes.c_uint32])
f_scan_pool_threads = _fn("sextant_scan_pool_threads", ctypes.c_uint32, [])

f_build_begin = _fn("sextant_build_begin", _void_p,
                    [_p(B), ctypes.c_uint32, _p(SextantFilterColDef),
                     ctypes.c_uint32, ctypes.c_int, _c, ctypes.c_size_t])
f_build_push = _fn("sextant_build_push", ctypes.c_int,
                   [_void_p, _p(ctypes.c_float), ctypes.c_uint32,
                    _p(_void_p), _p(ctypes.c_uint64), _p(ctypes.c_uint8),
                    _c, ctypes.c_size_t])
f_build_push_validity = _fn("sextant_build_push_validity", ctypes.c_int,
                            [_void_p, _p(ctypes.c_float), ctypes.c_uint32,
                             _p(_void_p), _p(_p(ctypes.c_uint8)),
                             _p(ctypes.c_uint64), _p(ctypes.c_uint8),
                             _c, ctypes.c_size_t])
f_build_finish = _fn("sextant_build_finish", ctypes.c_int,
                     [_void_p, _c, _c, ctypes.c_size_t])
f_build_abort = _fn("sextant_build_abort", None, [_void_p])

# ---------------------------------------------------------------------------
# Cached engine defaults (by value). Copy before overlaying user fields —
# these carry engine defaults such as adaptive_w_gap = -1 (AUTO) and
# plane_attach = 1.
# ---------------------------------------------------------------------------
_DEFAULT_BUILD_OPTS = f_default_build_opts()
_DEFAULT_SEARCH_OPTS = f_default_search_opts()


def default_build_opts() -> SextantBuildOpts:
    """Fresh copy of the engine's default build options."""
    by = f_default_build_opts()
    # Re-fetch each time (cheap) so callers can mutate freely.
    return by


def default_search_opts() -> SextantSearchOpts:
    return f_default_search_opts()
