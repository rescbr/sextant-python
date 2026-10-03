"""User-facing build/search option dataclasses.

Every field defaults to ``None`` meaning "engine default" — the field is
left untouched on the ctypes struct obtained from
``sextant_default_build_opts`` / ``sextant_default_search_opts``, so engine
defaults (e.g. adaptive_w_gap = -1 AUTO, plane_attach = 1) flow through.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import _core

__all__ = ["BuildOptions", "SearchOptions"]


@dataclass
class BuildOptions:
    quantizer: Optional[str] = None      # "pq", "local_pq", "scalar_lloydmax", "scalar_uniform", "local_scalar"
    pq_m: Optional[int] = None           # PQ subquantizers (0 = auto dim/4)
    k_root: Optional[int] = None
    leaf_capacity: Optional[int] = None  # 0 = 5000
    pca_dims: Optional[int] = None
    num_threads: Optional[int] = None
    max_lloyd_passes: Optional[int] = None
    metric: Optional[str] = None         # "l2sq" (default) or "ip"
    adaptive_probe_gap: Optional[float] = None  # build-time bake (0 = off)
    plane_attach: Optional[int] = None   # 1 = attach B1G routing plane (default on)
    plane_rank: Optional[int] = None
    staging_bytes: Optional[int] = None  # push-build RAM budget (0 = 256 MiB)
    metrics_path: Optional[str] = None   # JSON-lines build metrics file
    cardinality: Optional[str] = None    # cardinality-col spec ("name=on|off|auto", "auto", ...)
    stage_budget_mb: Optional[int] = None

    _METRICS = {"l2sq": _core.METRIC_L2SQ, "ip": _core.METRIC_IP}

    def _apply(self, s: ctypes.Structure) -> ctypes.Structure:
        """Overlay set fields onto a fresh copy of the engine defaults."""
        m = {k.upper(): v for k, v in self._METRICS.items()}
        for name, val in vars(self).items():
            if name.startswith("_") or val is None:
                continue
            if name == "metric":
                if not isinstance(val, str) or val.lower() not in m:
                    from .errors import SextantError
                    raise SextantError(
                        f"invalid metric {val!r}: expected 'l2sq' or 'ip'")
                setattr(s, "metric", m[val.lower()])
            elif name == "quantizer":
                setattr(s, "quantizer", str(val).encode("utf-8"))
            elif name == "metrics_path":
                setattr(s, "metrics_path", str(val).encode("utf-8"))
            else:
                setattr(s, name, val)
        return s


@dataclass
class SearchOptions:
    k: Optional[int] = None              # set internally by .search()
    n_probe: Optional[int] = None        # 0 = index default, 0xFFFFFFFF = all
    n_probe_ln: Optional[int] = None
    fastscan_W: Optional[int] = None
    adaptive_probe_gap: Optional[float] = None
    rerank: Optional[int] = None
    adaptive_w_gap: Optional[float] = None  # 0 = off, -1 = AUTO (engine default)
    search_threads: Optional[int] = None
    int8_scan: Optional[int] = None      # 0/1/-1 auto (engine default)
    exhaustive: Optional[int] = None
    probe_fraction: Optional[float] = None
    plane_pre_prune: Optional[float] = None
    # Optional (n, dim) float32 corpus for EXACT reranking: removes the
    # quantization ranking error entirely (see sextant_c.h). The caller
    # must keep the array alive; sextant-python pins it for the call.
    exact_rerank_base: Optional[object] = None

    def _apply(self, s: ctypes.Structure) -> ctypes.Structure:
        for name, val in vars(self).items():
            if name.startswith("_") or val is None:
                continue
            if name == "exact_rerank_base":
                arr = np.ascontiguousarray(np.asarray(val, dtype=np.float32))
                ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                s.exact_rerank_base = ptr
                # pin the array for the struct's lifetime
                setattr(s, "_pinned_rerank_base", (arr, ptr))
                continue
            setattr(s, name, val)
        return s
