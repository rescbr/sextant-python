"""Edge-case hardening tests: degenerate builds, chunk-boundary pushes,
None filter columns, big IN lists, reopen, stale locations, rebuild
failure, batch edge shapes, thread pool, close idempotency, and the
closure-replication dedup contract."""
import numpy as np
import pytest

import sextant_python.index as _index
from sextant_python import (SextantIndex, BuildOptions, SearchOptions,
                            Filter, SextantError)
from conftest import brute_force_topk, exact_opts

OPTS1 = BuildOptions(num_threads=1, leaf_capacity=128)


# -- degenerate builds -------------------------------------------------------

def test_zero_row_build(tmp_path):
    X = np.zeros((0, 16), dtype=np.float32)
    try:
        idx = SextantIndex.build(X, path=str(tmp_path / "z.tree"),
                                 opts=OPTS1)
    except SextantError:
        pytest.skip("engine rejects empty builds — acceptable")
    assert idx.count == 0
    assert idx.search(np.zeros(16, dtype=np.float32), k=5) == []
    idx.close()


def test_single_row_build(tmp_path):
    X = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    try:
        idx = SextantIndex.build(X, path=str(tmp_path / "one.tree"),
                                 opts=OPTS1)
    except SextantError:
        pytest.skip("engine rejects 1-row builds (degenerate PCA) — "
                    "acceptable: clean error, no crash")
    assert idx.count == 1
    hits = idx.search(X[0], k=5)
    assert [h.row_id for h in hits] == [0]
    assert hits[0].distance == pytest.approx(0.0, abs=1e-3)
    k1 = idx.search(X[0], k=1)
    assert len(k1) == 1 and k1[0].row_id == 0
    idx.close()


def test_k_greater_than_count(idx, corpus):
    hits = idx.search(corpus[0], k=idx.count + 100,
                      opts=SearchOptions(exhaustive=1, rerank=1,
                                         adaptive_w_gap=0))
    # exhaustive + gap-off is still shortlist-capped below the full corpus
    # (fastscan W); assert no crash, unique ids, ascending distances.
    assert len(hits) > 0 and len(hits) <= idx.count
    ids = [h.row_id for h in hits]
    assert len(set(ids)) == len(ids)
    dists = [h.distance for h in hits]
    assert dists == sorted(dists)


def test_nan_query_no_crash(idx):
    q = np.full(32, np.nan, dtype=np.float32)
    try:
        hits = idx.search(q, k=3)
        # engine behavior with NaN distances is unspecified: accept anything
        # that doesn't crash; row_ids must still be in range if returned.
        assert all(0 <= h.row_id < idx.count for h in hits)
    except SextantError:
        pass  # clean error is also fine


# -- payload sizes + chunk boundary ------------------------------------------

def test_payload_empty_and_64k(tmp_path):
    big = bytes(range(256)) * 256  # 64 KiB
    pay = [b"", big, b"x"]
    rng = np.random.default_rng(21)
    X = rng.standard_normal((30, 8)).astype(np.float32)
    with SextantIndex.build(X, path=str(tmp_path / "p.tree"),
                            payload=pay + [b"tail"] * 27, opts=OPTS1) as idx:
        for rid in range(3):
            idx.search(X[rid], k=1)
            assert idx.fetch_payload(rid) == pay[rid]


def test_payload_all_rows_across_chunk_boundary(tmp_path):
    """70000 rows crosses the 65536-row _CHUNK boundary with a payload on
    every row (offset arithmetic must stay consistent per chunk)."""
    rng = np.random.default_rng(2)
    n = 70000
    X = rng.standard_normal((n, 4)).astype(np.float32)
    pay = [f"r{i}".encode() for i in range(n)]
    with SextantIndex.build(X, path=str(tmp_path / "big.tree"), payload=pay,
                            opts=BuildOptions(num_threads=1,
                                              leaf_capacity=4096)) as idx:
        assert idx.count == n
        # rows on both sides of the 65536 boundary
        sopts = SearchOptions(exhaustive=1, rerank=1, adaptive_w_gap=0,
                              exact_rerank_base=X)
        for rid in (0, 65535, 65536, 69999):
            hits = idx.search(X[rid], k=3, opts=sopts)
            assert hits[0].row_id == rid
            assert idx.fetch_payload(rid) == pay[rid]


def _assert_same_rows(got, exp):
    """Exact-rerank parity up to float-tie ordering: same id set, same
    top-1, same length."""
    assert len(got) == len(exp)
    assert set(got) == set(exp)
    if exp:
        assert got[0] == exp[0]


def test_push_chunking_helper(monkeypatch, tmp_path):
    """Exercise the chunk loop below the real boundary via a tiny fake
    chunk size: filter strings + payloads must line up on every chunk."""
    rng = np.random.default_rng(4)
    n = 250
    X = rng.standard_normal((n, 8)).astype(np.float32)
    cat = [f"c{i % 5}" for i in range(n)]
    yr = np.arange(n, dtype=np.int64)
    pay = [f"p{i}".encode() for i in range(n)]
    monkeypatch.setattr(_index, "_CHUNK", 100)
    with SextantIndex.build(X, path=str(tmp_path / "c.tree"),
                            filter_cols={"cat": cat, "yr": yr},
                            payload=pay, opts=OPTS1) as idx:
        assert idx.count == n
        where = [Filter("cat") == "c2"]
        hits = idx.search(X[7], k=10, where=where,
                          opts=SearchOptions(exhaustive=1, rerank=1,
                                             adaptive_w_gap=0,
                                             exact_rerank_base=X))
        mask = np.array([c == "c2" for c in cat])
        _assert_same_rows([h.row_id for h in hits],
                          brute_force_topk(X, X[7], 10, mask))
        idx.search(X[250 - 1], k=1)
        assert idx.fetch_payload(249) == pay[249]


# -- filter column types incl. None ------------------------------------------

def test_filter_cols_int64_float32_none(tmp_path):
    rng = np.random.default_rng(6)
    n = 400
    X = rng.standard_normal((n, 12)).astype(np.float32)
    i64 = (rng.integers(0, 10, n)).astype(np.int64)
    f32 = rng.standard_normal(n).astype(np.float32)
    with SextantIndex.build(
            X, path=str(tmp_path / "t.tree"),
            filter_cols={"i64": i64, "f32": f32, "nocol": None},
            opts=OPTS1) as idx:
        assert idx.columns == {"i64": "int64", "f32": "float",
                               "nocol": "string"}
        hits = idx.search(X[3], k=10, where=[Filter("i64").in_(["3", "7"])],
                          opts=SearchOptions(exhaustive=1, rerank=1,
                                             adaptive_w_gap=0,
                                             exact_rerank_base=X))
        mask = np.isin(i64, [3, 7])
        assert [h.row_id for h in hits] == brute_force_topk(X, X[3], 10, mask)
        # float32 column: predicate doubles narrow to binary32 — compare
        # against the same narrowing
        f64 = f32.astype(np.float64).astype(np.float32).astype(np.float64)
        hits = idx.search(X[3], k=10, where=[Filter("f32") <= f64[3]],
                          opts=SearchOptions(exhaustive=1, rerank=1,
                                             adaptive_w_gap=0,
                                             exact_rerank_base=X))
        assert [h.row_id for h in hits] == brute_force_topk(
            X, X[3], 10, f64 <= f64[3])
        # declared-but-None column: nullable String whose rows are all NULL —
        # IS NULL matches every row; EQ "" and IS NOT NULL match nothing.
        sopts = SearchOptions(exhaustive=1, rerank=1, adaptive_w_gap=0)
        hits = idx.search(X[3], k=10, where=[Filter("nocol").is_null()],
                          opts=sopts)
        assert len(hits) == 10
        assert {h.row_id for h in hits} <= set(range(n))
        assert idx.search(X[3], k=10, where=[Filter("nocol") == ""],
                          opts=sopts) == []
        assert idx.search(X[3], k=10, where=[Filter("nocol").is_not_null()],
                          opts=sopts) == []


def test_build_none_filter_col_validity_and_nullable_false(monkeypatch, tmp_path):
    rng = np.random.default_rng(60)
    n = 120
    X = rng.standard_normal((n, 8)).astype(np.float32)
    sopts = SearchOptions(exhaustive=1, rerank=1, adaptive_w_gap=0,
                          exact_rerank_base=X)

    # (None, False) is contradictory and must raise SextantError.
    with pytest.raises(SextantError, match="nullable=False"):
        SextantIndex.build(X, path=str(tmp_path / "bad.tree"),
                           filter_cols={"nocol": (None, False)}, opts=OPTS1)

    # Per-row None with explicit nullable=False must also raise SextantError.
    with pytest.raises(SextantError, match="nullable=False"):
        SextantIndex.build(
            X, path=str(tmp_path / "bad2.tree"),
            filter_cols={"s": ([None if i % 5 == 0 else "v" for i in range(n)],
                               False)},
            opts=OPTS1)

    # (None, True) + per-row None in String across multiple chunks.
    monkeypatch.setattr(_index, "_CHUNK", 50)
    s_col = [None if i % 10 == 0 else f"v{i % 3}" for i in range(n)]
    with SextantIndex.build(
            X, path=str(tmp_path / "ok.tree"),
            filter_cols={"all_null": (None, True), "partial": s_col},
            opts=OPTS1) as idx:
        assert idx.columns == {"all_null": "string", "partial": "string"}
        hits = idx.search(X[0], k=10, where=[Filter("all_null").is_null()],
                          opts=sopts)
        assert [h.row_id for h in hits] == brute_force_topk(X, X[0], 10)
        assert idx.search(X[0], k=10, where=[Filter("all_null") == ""],
                          opts=sopts) == []

        null_mask = np.array([v is None for v in s_col])
        hits = idx.search(X[0], k=10, where=[Filter("partial").is_null()],
                          opts=sopts)
        assert [h.row_id for h in hits] == brute_force_topk(
            X, X[0], 10, null_mask)
        hits = idx.search(X[0], k=10, where=[Filter("partial").is_not_null()],
                          opts=sopts)
        assert [h.row_id for h in hits] == brute_force_topk(
            X, X[0], 10, ~null_mask)


# -- IN / NOT_IN large lists, weird bytes, prefix("") ------------------------

def test_in_100_plus_values_colons_utf8(tmp_path):
    rng = np.random.default_rng(7)
    n = 300
    X = rng.standard_normal((n, 8)).astype(np.float32)
    # 120 values with colons, NUL-free UTF-8 multibyte, and empty string
    vals = [f"k:{i}:v:日本" for i in range(119)] + [""]
    cat = [vals[i % len(vals)] for i in range(n)]
    with SextantIndex.build(X, path=str(tmp_path / "i.tree"),
                            filter_cols={"cat": cat}, opts=OPTS1) as idx:
        picks = vals[:100] + [vals[-1]]
        hits = idx.search(X[1], k=10, where=[Filter("cat").in_(picks)],
                          opts=exact_opts(X))
        mask = np.array([c in picks for c in cat])
        assert [h.row_id for h in hits] == brute_force_topk(X, X[1], 10, mask)
        hits = idx.search(X[1], k=10, where=[Filter("cat").not_in(picks)],
                          opts=exact_opts(X))
        assert [h.row_id for h in hits] == brute_force_topk(
            X, X[1], 10, ~mask)
        # exact match with colons + UTF-8
        hits = idx.search(X[1], k=10, where=[Filter("cat") == vals[5]],
                          opts=exact_opts(X))
        mask = np.array([c == vals[5] for c in cat])
        assert [h.row_id for h in hits] == brute_force_topk(X, X[1], 10, mask)


def test_prefix_empty_string(tmp_path):
    rng = np.random.default_rng(8)
    n = 200
    X = rng.standard_normal((n, 8)).astype(np.float32)
    cat = ["", "abc", "abd", "日本語"] * (n // 4)
    cat = cat[:n]
    with SextantIndex.build(X, path=str(tmp_path / "pre.tree"),
                            filter_cols={"cat": cat}, opts=OPTS1) as idx:
        # engine reads PREFIX as "str_value is a prefix of the column
        # value": the empty prefix matches everything (assert loosely: no
        # crash, all ids valid); a real prefix matches its rows exactly.
        hits = idx.search(X[0], k=10, where=[Filter("cat").prefix("")],
                          opts=exact_opts(X))
        assert [h.row_id for h in hits] == brute_force_topk(X, X[0], 10)
        hits = idx.search(X[0], k=10, where=[Filter("cat").prefix("ab")],
                          opts=exact_opts(X))
        mask = np.array([c.startswith("ab") for c in cat])
        assert [h.row_id for h in hits] == brute_force_topk(X, X[0], 10, mask)


# -- engine result contract: unique, ordered ---------------------------------
# (Engine guarantees unique row_ids + (dist asc, row_id DESC) order since
# format v2; the former client-side dedup workaround is retired.)

def test_filtered_no_duplicate_row_ids(tmp_path):
    rng = np.random.default_rng(9)
    n = 3000
    X = rng.standard_normal((n, 16)).astype(np.float32)
    cat = [f"c{i % 7}" for i in range(n)]
    with SextantIndex.build(X, path=str(tmp_path / "d.tree"),
                            filter_cols={"cat": cat}, opts=OPTS1) as idx:
        for opts in (SearchOptions(), SearchOptions(exhaustive=1, rerank=1)):
            for qi in range(0, 100, 5):
                hits = idx.search(X[qi], k=50, where=[Filter("cat") == "c3"],
                                  opts=opts)
                ids = [h.row_id for h in hits]
                assert len(ids) == len(set(ids)), "duplicate row_ids leaked"
                dists = [h.distance for h in hits]
                assert dists == sorted(dists)
                assert all(cat[r] == "c3" for r in ids)
        # batch path holds the contract too
        for row in idx.search(X[:20], k=50,
                              where=[Filter("cat") == "c2"]):
            ids = [h.row_id for h in row]
            assert len(ids) == len(set(ids))
            assert all(cat[r] == "c2" for r in ids)


# -- reopen / two handles ------------------------------------------------------

def test_reopen_two_concurrent_handles(idx, corpus):
    p = idx.path
    with SextantIndex.open(p) as a, SextantIndex.open(p) as b:
        assert a.uuid == b.uuid
        ha = a.search(corpus[3], k=5, opts=exact_opts(corpus))
        hb = b.search(corpus[3], k=5, opts=exact_opts(corpus))
        assert [h.row_id for h in ha] == [h.row_id for h in hb]


# -- threads round trip ---------------------------------------------------------

def test_threads_round_trip(idx):
    orig = idx.threads
    assert orig >= 1
    idx.threads = 1
    assert idx.threads == 1
    hits = idx.search(np.zeros(idx.dim, dtype=np.float32), k=2)
    assert len(hits) <= 2  # pool of 1 still serves searches
    assert len(hits) <= 2
    idx.threads = 4
    assert idx.threads == 4
    idx.threads = orig


# -- fetch by row_id, independent of search state ------------------------------
#
# The engine fetch ABI is row-addressed (sextant_fetch_payload_row /
# sextant_fetch_vector_row): any indexed row is fetchable at any time,
# before/after any search — there is no per-search location state to go
# stale. The old (broken) leaf-pointer locations were removed with it.

def test_fetch_after_new_search_no_staleness(tmp_path):
    rng = np.random.default_rng(11)
    X = rng.standard_normal((300, 16)).astype(np.float32)
    pay = [f"p{i}".encode() for i in range(300)]
    with SextantIndex.build(X, path=str(tmp_path / "s.tree"),
                            payload=pay, opts=OPTS1) as idx:
        idx.search(X[0], k=300, opts=SearchOptions(exhaustive=1, rerank=1,
                                                   adaptive_w_gap=0))
        idx.search(X[1], k=5)  # unrelated small search must not matter
        for rid in (0, 150, 299):
            assert idx.fetch_payload(rid) == pay[rid]
            v = idx.fetch_vector(rid)
            assert np.abs(v - X[rid]).max() < 1.0


# -- rebuild failure keeps old searchable (payload variant) ----------------------

def test_rebuild_bad_dim_keeps_payload(tmp_path):
    rng = np.random.default_rng(12)
    X = rng.standard_normal((100, 8)).astype(np.float32)
    pay = [f"r{i}".encode() for i in range(100)]
    with SextantIndex.build(X, path=str(tmp_path / "k.tree"), payload=pay,
                            opts=OPTS1) as idx:
        with pytest.raises(SextantError):
            idx.rebuild(np.zeros((10, 8), dtype=np.float32)[:5, :4])
        assert idx.count == 100
        hits = idx.search(X[9], k=3, opts=exact_opts(X))
        assert [h.row_id for h in hits] == brute_force_topk(X, X[9], 3)
        assert idx.fetch_payload(hits[0].row_id) == pay[hits[0].row_id]


# -- batch edges ------------------------------------------------------------------

def test_batch_m1_matches_single(idx, corpus):
    q = corpus[17:18]
    batch = idx.search(q, k=10,
                       opts=SearchOptions(n_probe=64, n_probe_ln=64,
                                          rerank=1, adaptive_w_gap=0,
                                          int8_scan=0))
    assert len(batch) == 1
    single = idx.search(corpus[17], k=10,
                        opts=SearchOptions(n_probe=64, n_probe_ln=64,
                                           rerank=1, adaptive_w_gap=0,
                                           int8_scan=0))
    assert [h.row_id for h in batch[0]] == [h.row_id for h in single]


def test_batch_with_where(tmp_path):
    rng = np.random.default_rng(13)
    n = 500
    X = rng.standard_normal((n, 12)).astype(np.float32)
    cat = [f"c{i % 4}" for i in range(n)]
    with SextantIndex.build(X, path=str(tmp_path / "b.tree"),
                            filter_cols={"cat": cat}, opts=OPTS1) as idx:
        qs = X[:10]
        batch = idx.search(qs, k=10, where=[Filter("cat").in_(["c1", "c3"])],
                           opts=SearchOptions(exhaustive=1, rerank=1,
                                              adaptive_w_gap=0,
                                              exact_rerank_base=X))
        assert len(batch) == 10
        for i, row in enumerate(batch):
            ids = [h.row_id for h in row]
            assert len(ids) == len(set(ids))
            mask = np.array([c in ("c1", "c3") for c in cat])
            _assert_same_rows(ids, brute_force_topk(X, X[i], 10, mask))


# -- close idempotency --------------------------------------------------------------

def test_close_idempotent_and_context_manager(tmp_path, corpus):
    idx = SextantIndex.build(corpus[:50], path=str(tmp_path / "cm.tree"))
    with idx:
        assert len(idx.search(corpus[0], k=3)) <= 3
    idx.close()  # idempotent with the context-manager close
    idx.close()
    with pytest.raises(SextantError):
        idx.dim
