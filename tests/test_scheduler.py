import threading
import time

import numpy as np
import pytest

from sextant_python import (SextantIndex, BuildOptions, SearchOptions, Filter,
                            Scheduler, SchedulerStats, SextantError)
from conftest import brute_force_topk, exact_opts

N, DIM = 2000, 32
LANGS = ["en", "ja", "xx"]

# Explicit probe counts + no adaptive-W cut: scheduler and direct search
# then run the identical batch kernel (see test_batch_parity.py).
PARITY = SearchOptions(n_probe=64, n_probe_ln=64, rerank=1, adaptive_w_gap=0,
                       int8_scan=0)


@pytest.fixture(scope="module")
def sidx(tmp_path_factory):
    rng = np.random.default_rng(7)
    X = rng.standard_normal((N, DIM)).astype(np.float32)
    lang = [LANGS[i % 3] for i in range(N)]
    d = tmp_path_factory.mktemp("sched")
    idx = SextantIndex.build(X, path=str(d / "s.tree"),
                             filter_cols={"lang": lang},
                             opts=BuildOptions(num_threads=1,
                                               leaf_capacity=256))
    yield idx, X, lang
    idx.close()


def _fresh(idx, **kw):
    """Scheduler with a sane small window so tests stay fast."""
    kw.setdefault("window_max_us", 5000)
    kw.setdefault("idle_close_us", 100)
    return idx.scheduler(**kw)


# -- lifecycle -----------------------------------------------------------------

def test_create_defaults_and_context_manager(sidx):
    idx, X, _ = sidx
    with _fresh(idx) as s:
        assert isinstance(s, Scheduler)
        assert isinstance(s.stats(), SchedulerStats)
        assert len(s.submit(X[0], k=5)) == 5
    assert s._h is None
    s.stop()  # idempotent


def test_submit_after_stop_raises_without_blocking(sidx):
    idx, X, _ = sidx
    s = _fresh(idx)
    s.submit(X[0], k=3)
    s.stop()  # frees the handle
    t0 = time.monotonic()
    with pytest.raises(SextantError):
        s.submit(X[0], k=3)
    with pytest.raises(SextantError):
        s.stats()
    assert time.monotonic() - t0 < 2.0


def test_index_close_stops_live_scheduler(sidx):
    idx, X, _ = sidx
    s = _fresh(idx)
    s.submit(X[0], k=3)
    idx._stop_schedulers()  # what close()/rebuild() do before the handle goes
    assert s._h is None
    with pytest.raises(SextantError):
        s.submit(X[0], k=3)
    assert len(idx.search(X[0], k=3)) == 3  # index itself still fine


def test_opts_must_not_set_k(sidx):
    idx, *_ = sidx
    with pytest.raises(SextantError):
        _fresh(idx, opts=SearchOptions(k=5))


def test_bad_query_raises(sidx):
    idx, X, _ = sidx
    with _fresh(idx) as s:
        with pytest.raises(SextantError):
            s.submit(np.zeros(DIM + 1, dtype=np.float32), k=3)
        with pytest.raises(SextantError):
            s.submit(X[0], k=0)


# -- search --------------------------------------------------------------------

def test_single_submit_matches_direct_search(sidx):
    idx, X, _ = sidx
    rng = np.random.default_rng(3)
    qs = X[rng.choice(N, 6, replace=False)]
    with _fresh(idx, opts=PARITY) as s:
        for q in qs:
            hits = s.submit(q, k=10)
            direct = idx.search(q, k=10, opts=PARITY)
            assert [h.row_id for h in hits] == [h.row_id for h in direct]
            for a, b in zip(hits, direct):
                assert a.distance == pytest.approx(b.distance, abs=1e-4)
        # n_probe=64 is NOT exhaustive (codes lossy): decoded ranking only
        # overlaps brute force, same as the plain single-query path.
        for q in qs:
            got = [h.row_id for h in s.submit(q, k=10)]
            assert len(set(got) & set(brute_force_topk(X, q, 10))) >= 6


def test_exact_rerank_base_is_bruteforce_exact(sidx):
    """exact_rerank_base memory is caller-owned: the scheduler must keep
    honouring the array for its whole lifetime."""
    idx, X, _ = sidx
    with _fresh(idx, opts=exact_opts(X)) as s:
        for i in (0, 777, 1999):
            s.submit(X[i], k=3)  # let some time pass between uses
            got = [h.row_id for h in s.submit(X[i], k=10)]
            assert got == brute_force_topk(X, X[i], 10)


def test_batch_of_queries(sidx):
    """2-D submit -> per-query lists; sequential and concurrent callers
    both serve every query with the direct-search top-1 and sane recall."""
    idx, X, _ = sidx
    rng = np.random.default_rng(5)
    ids = rng.choice(N, 24, replace=False)
    qs = X[ids]
    with _fresh(idx, max_window_queries=8, max_inflight_windows=2) as s:
        out = s.submit(qs, k=10)
        assert len(out) == 24
        for i, hits in enumerate(out):
            assert len(hits) == 10
            assert hits[0].row_id == ids[i]
            assert [h.distance for h in hits] == sorted(
                h.distance for h in hits)
        # concurrent arrivals: what actually coalesces into windows
        got = {}
        t0 = time.monotonic()
        threads = [threading.Thread(
            target=lambda i=i: got.__setitem__(i, s.submit(qs[i], k=10)))
            for i in range(24)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert time.monotonic() - t0 < 10
        assert len(got) == 24
        for i in range(24):
            assert [h.row_id for h in got[i]] == [h.row_id for h in out[i]]
        snap = s.stats()
        assert snap.queries >= 24
        assert snap.windows >= 1


def test_filtered_submit(sidx):
    idx, X, lang = sidx
    where = [Filter("lang") == "ja"]
    mask = np.array([l == "ja" for l in lang])
    with _fresh(idx, opts=exact_opts(X)) as s:
        for i in (4, 1001):
            got = [h.row_id for h in s.submit(X[i], k=10, where=where)]
            assert got == brute_force_topk(X, X[i], 10, mask)
            direct = idx.search(X[i], k=10, where=where,
                                opts=exact_opts(X))
            assert got == [h.row_id for h in direct]


def test_per_request_probe_fraction_and_delay(sidx):
    idx, X, _ = sidx
    q = X[11]
    base = SearchOptions(exhaustive=1, rerank=1, exact_rerank_base=X)
    with _fresh(idx, window_max_us=50_000, opts=base) as s:
        # Immediate class: must not wait out the 50 ms window.
        t0 = time.monotonic()
        hits = s.submit(q, k=10, max_delay_us=1, probe_fraction=0.5)
        assert time.monotonic() - t0 < 0.2
        assert [h.row_id for h in hits] == brute_force_topk(X, q, 10)
        # Batchable class: accepted, same results.
        hits = s.submit(q, k=10, max_delay_us=60_000, probe_fraction=0.25)
        assert [h.row_id for h in hits] == brute_force_topk(X, q, 10)


# -- stats ---------------------------------------------------------------------

def test_stats_snapshot_and_reset(sidx):
    idx, X, _ = sidx
    with _fresh(idx) as s:
        s.stats()  # drain
        for i in range(5):
            s.submit(X[i], k=5)
        snap = s.stats()
        assert isinstance(snap, SchedulerStats)
        assert snap.queries == 5
        assert snap.cache_hits == 0
        assert 1 <= snap.windows <= 5
        assert snap.sweep_ns > 0
        assert snap.peak_inflight >= 1
        assert snap.delay_p50_ns > 0 and snap.delay_p99_ns >= snap.delay_p50_ns
        # counters RESET on every read
        again = s.stats()
        assert again.queries == 0 and again.windows == 0
        assert again.cache_hits == 0 and again.sweep_ns == 0
        assert again.delay_p50_ns == 0 and again.delay_p99_ns == 0


def test_result_cache_hits(sidx):
    idx, X, _ = sidx
    with _fresh(idx, result_cache_entries=16) as s:
        a = s.submit(X[9], k=5)
        b = s.submit(X[9], k=5)
        assert [(h.row_id, h.distance) for h in a] == \
               [(h.row_id, h.distance) for h in b]
        snap = s.stats()
        assert snap.queries == 2 and snap.cache_hits == 1
        s.submit(X[9], k=3)  # different k = different cache key
        assert s.stats().cache_hits == 0
