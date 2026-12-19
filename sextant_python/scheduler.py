"""Request scheduler: windowing layer over search for single-query arrival
streams (sextant_c.h "Request scheduler" section).

Obtain one from an open index::

    with idx.scheduler(opts=SearchOptions(n_probe=64)) as sched:
        hits = sched.submit(query, k=10, where=[Filter("lang") == "ja"])
        snap = sched.stats()          # delta snapshot, counters reset

Engine contract honoured here:

* ``stop()`` FREES the scheduler handle. It is idempotent here; afterwards
  ``submit``/``stats`` raise :class:`SextantError` without blocking.
* The index must outlive the scheduler. ``SextantIndex.close()`` /
  ``rebuild()`` stop any scheduler still alive on that index first.
* ``stats()`` counters RESET on every read (a metrics loop owns the
  numbers after reading them).
* ``SearchOptions.exact_rerank_base`` memory is caller-owned: the
  scheduler pins the array for its whole lifetime.
"""
from __future__ import annotations

import ctypes
import weakref
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from . import _core
from ._core import SextantSchedulerConfig, SextantSchedulerStats, errbuf, check
from .errors import SextantError
from .filters import Filter, to_predicates
from .index import Hit
from .options import SearchOptions

__all__ = ["Scheduler", "SchedulerStats"]


@dataclass(frozen=True)
class SchedulerStats:
    """Delta since the previous ``Scheduler.stats()`` call (the engine
    resets its counters on every read). Delay percentiles are 0 when no
    query was dispatched in the period."""
    windows: int             # windows dispatched
    queries: int             # queries served (incl. cache hits)
    cache_hits: int          # exact-repeat cache resolutions
    sweep_ns: int            # total search_batch wall time
    peak_inflight: int       # max concurrent sweeps observed
    delay_p50_ns: int        # submit -> dispatch delay, median
    delay_p99_ns: int        # submit -> dispatch delay, 99th pct


class Scheduler:
    """Serving-layer scheduler over one open :class:`SextantIndex`.

    ``submit`` blocks until the query's window has been swept and its
    results are ready; it is thread-safe. ``opts`` is the base
    :class:`SearchOptions` every submitted query inherits (k, predicates,
    probe_fraction can be overridden per submit). Zero-valued knobs keep
    the engine defaults (see ``SextantIndex.scheduler``).
    """

    def __init__(self, index, opts: Optional[SearchOptions], **cfg):
        index._require_open()
        dim = index.dim
        if opts is not None and opts.k not in (None, 0):
            raise SextantError(
                "scheduler opts must not set k; pass k per submit()")
        base = index._search_opts(0, opts)
        config = SextantSchedulerConfig()
        # `base` and everything it pins (exact_rerank_base array) stay
        # referenced on self for the scheduler's lifetime: the engine
        # keeps the exact_rerank_base pointer, and ctypes struct
        # c_char_p fields hold their own bytes refs only while the struct
        # lives.
        config.base = ctypes.pointer(base)
        config.window_max_us = int(cfg.get("window_max_us", 0))
        config.idle_close_us = int(cfg.get("idle_close_us", 0))
        config.max_window_queries = int(cfg.get("max_window_queries", 0))
        config.result_cache_entries = int(cfg.get("result_cache_entries", 0))
        config.search_threads = int(cfg.get("search_threads", 0))
        config.max_inflight_windows = int(cfg.get("max_inflight_windows", 0))
        err = errbuf()
        h = _core.f_scheduler_create(index._h, ctypes.byref(config),
                                     err, len(err))
        if not h:
            raise SextantError(
                f"sextant_scheduler_create failed: "
                f"{err.value.decode('utf-8', 'replace')}")
        self._h = h
        self._index = weakref.ref(index)
        self._dim = dim
        self._base = base          # pins exact_rerank_base too
        self._config = config      # pins base pointer
        index._register_scheduler(self)

    # -- search ---------------------------------------------------------------

    def submit(self, query, k: int = 10, *, where: Optional[List[Filter]] = None,
               max_delay_us: int = 0, probe_fraction: float = 0.0):
        """Submit one query (1-D) -> list[Hit], or a (m, dim) 2-D array ->
        list of per-query lists (submitted one by one; concurrent callers
        are what coalesce into windows).

        ``where``: conjunct list of Filters. ``max_delay_us``: queueing
        delay this request accepts (0 = the scheduler's window_max_us).
        ``probe_fraction`` (0 = base): per-request recall-depth knob.
        Raises SextantError (without blocking) after ``stop()``."""
        q = np.ascontiguousarray(np.asarray(query, dtype=np.float32))
        if q.ndim == 2:
            if q.shape[1] != self._dim:
                raise SextantError(
                    f"query must be 2-D (m, {self._dim}); got {q.shape}")
            return [self._submit_one(q[i], k, where, max_delay_us,
                                     probe_fraction) for i in range(q.shape[0])]
        if q.ndim != 1:
            raise SextantError("query must be 1-D (dim,) or 2-D (m, dim); "
                               f"got shape {q.shape}")
        return self._submit_one(q, k, where, max_delay_us, probe_fraction)

    def _submit_one(self, q: np.ndarray, k, where, max_delay_us,
                    probe_fraction):
        h = self._require_open()
        if q.shape[0] != self._dim:
            raise SextantError(f"query dim {q.shape[0]} != index dim "
                               f"{self._dim}")
        if k <= 0:
            raise SextantError("k must be positive")
        preds, npred, keep = to_predicates(where or [])
        rids = (ctypes.c_uint64 * k)()
        dists = (ctypes.c_float * k)()
        try:
            err = errbuf()
            n = check(_core.f_scheduler_submit(
                h, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(k),
                preds, npred, int(max_delay_us), float(probe_fraction),
                rids, dists, k, err, len(err)), err, "scheduler submit")
        finally:
            del keep
        return [Hit(int(rids[i]), float(dists[i])) for i in range(n)]

    # -- observability --------------------------------------------------------

    def stats(self) -> SchedulerStats:
        """Delta snapshot since the previous call. Counters RESET on every
        read."""
        h = self._require_open()
        st = SextantSchedulerStats()
        check(_core.f_scheduler_stats(h, ctypes.byref(st)), errbuf(),
              "scheduler stats")
        return SchedulerStats(int(st.windows), int(st.queries),
                              int(st.cache_hits), int(st.sweep_ns),
                              int(st.peak_inflight), int(st.delay_p50_ns),
                              int(st.delay_p99_ns))

    # -- lifecycle ------------------------------------------------------------

    def stop(self) -> None:
        """Drain the queue, resolve pending submits, stop the sweeper and
        FREE the scheduler. The handle is dead afterwards (further
        submits raise SextantError). Idempotent."""
        h = getattr(self, "_h", None)
        if h:
            self._h = None
            ix = self._index()
            if ix is not None:
                ix._unregister_scheduler(self)
            _core.f_scheduler_stop(h)

    def _require_open(self):
        if not getattr(self, "_h", None):
            raise SextantError("scheduler is stopped")
        return self._h

    def __enter__(self) -> "Scheduler":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def __del__(self):  # best-effort; no reference cycles
        try:
            self.stop()
        except Exception:
            pass

    def __repr__(self) -> str:
        state = "running" if getattr(self, "_h", None) else "stopped"
        return f"Scheduler(dim={getattr(self, '_dim', '?')}, {state})"
