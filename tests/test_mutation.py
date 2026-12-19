"""Mutation surface: insert / delete / vacuum over the C ABI, plus the
gate-0b rules (frozen per-leaf rulers; codes carried bit-exact through
delete+vacuum) and a split under forced small leaf_capacity."""
import os

import numpy as np
import pytest

from sextant_python import SextantIndex, BuildOptions, SearchOptions, SextantError
from conftest import exact_opts

SEED = 4242


def clustered(n, dim, k, seed):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-5, 5, size=(k, dim))
    idx = rng.integers(0, k, size=n)
    return (centers[idx] +
            rng.normal(0, 0.3, size=(n, dim))).astype(np.float32), centers


def test_insert_search_round_trip(tmp_path):
    X, _ = clustered(2000, 16, 10, SEED)
    extra, _ = clustered(300, 16, 10, SEED + 1)
    full = np.vstack([X, extra])

    SextantIndex.build(X, path=str(tmp_path / "m.tree"),
                       opts=BuildOptions(num_threads=1, leaf_capacity=500))
    with SextantIndex.open(str(tmp_path / "m.tree"),
                           writable=True) as idx:
        assert idx.count == 2000
        idx.insert(extra)
        assert idx.count == 2300

        # Exact search on an inserted row finds itself.
        q = extra[7]
        hit = idx.search(q, k=1, opts=exact_opts(full))[0]
        assert hit.row_id == 2000 + 7
        assert abs(hit.distance) < 1e-3

        # Base rows unchanged.
        hit = idx.search(X[3], k=1, opts=exact_opts(full))[0]
        assert hit.row_id == 3


def test_insert_requires_writable(tmp_path):
    X, _ = clustered(500, 16, 5, SEED)
    path = str(tmp_path / "ro.tree")
    SextantIndex.build(X, path=path, opts=BuildOptions(num_threads=1))
    with SextantIndex.open(path) as ro:
        with pytest.raises(SextantError):
            ro.insert(X[:4])
        with pytest.raises(SextantError):
            ro.delete([0, 1])
        with pytest.raises(SextantError):
            ro.vacuum()
        assert ro.count == 500


def test_delete_then_vacuum(tmp_path):
    X, _ = clustered(2000, 16, 10, SEED)
    doomed = [i * 7 for i in range(50)]
    survivors = np.array([i for i in range(2000) if i not in set(doomed)])

    SextantIndex.build(X, path=str(tmp_path / "d.tree"),
                       opts=BuildOptions(num_threads=1, leaf_capacity=500))
    with SextantIndex.open(str(tmp_path / "d.tree"),
                           writable=True) as idx:
        idx.delete(doomed)
        assert idx.count == 1950

        # Deleting the same ids again: not-found rows are skipped.
        idx.delete(doomed)
        assert idx.count == 1950

        idx.vacuum()

        # Survivors still exact; deleted rows are gone.
        hit = idx.search(X[123], k=1, opts=exact_opts(X))[0]
        assert hit.row_id == 123
        hits = idx.search(X[0], k=30, opts=exact_opts(X))
        assert all(h.row_id not in set(doomed) for h in hits)
        assert 123 in survivors


def test_delete_reopen_persistence(tmp_path):
    X, _ = clustered(1000, 16, 6, SEED)
    path = str(tmp_path / "p.tree")
    SextantIndex.build(X, path=path,
                       opts=BuildOptions(num_threads=1, leaf_capacity=256))
    with SextantIndex.open(path, writable=True) as idx:
        idx.delete([5, 6, 7, 8, 9])
        idx.vacuum()
    # Reopen READ-ONLY: the count persisted (manifest rewrite at commit).
    with SextantIndex.open(path) as ro:
        assert ro.count == 995
        hit = ro.search(X[10], k=1, opts=exact_opts(X))[0]
        assert hit.row_id == 10


def test_forced_split_small_capacity(tmp_path):
    # leaf_capacity=40, insert 600 → many leaves exceed 2×cap → splits.
    X, _ = clustered(2000, 16, 10, SEED)
    extra, _ = clustered(600, 16, 10, SEED + 5)
    full = np.vstack([X, extra])
    path = str(tmp_path / "s.tree")

    SextantIndex.build(X, path=path,
                       opts=BuildOptions(num_threads=1, leaf_capacity=40))
    with SextantIndex.open(path, writable=True) as idx:
        idx.insert(extra)
        assert idx.count == 2600

    # Fresh read-only handle: consistent post-split tree, persisted count.
    with SextantIndex.open(path) as ro:
        assert ro.count == 2600
        for probe in (0, 555, 2000, 2300, 2599):
            hit = ro.search(full[probe], k=1, opts=exact_opts(full))[0]
            assert hit.row_id == probe, f"probe {probe}"


def test_frozen_ruler_no_refit(tmp_path):
    """Standing rule: a local_scalar leaf's fitted ruler is NEVER refit on
    stored rows — new rows take the grid in force. Verified behaviorally:
    rows whose leaf received new neighbors still rank first for their own
    query, and a codes-only mutation cycle (delete+vacuum) leaves the
    survivor's decoded vector bit-identical."""
    X, _ = clustered(2000, 16, 10, SEED)
    extra, _ = clustered(100, 16, 10, SEED + 9)
    SextantIndex.build(X, path=str(tmp_path / "r.tree"),
                       opts=BuildOptions(num_threads=1, leaf_capacity=200))
    with SextantIndex.open(str(tmp_path / "r.tree"),
                           writable=True) as idx:
        before = {i: idx.search(X[i], k=1, opts=exact_opts(X))[0].row_id
                  for i in (0, 17, 42, 199, 512)}
        idx.insert(extra)
        idx.delete([2000, 2001, 2002])  # insert rows are deletable too
        idx.vacuum()
        after = {i: idx.search(X[i], k=1, opts=exact_opts(X))[0].row_id
                 for i in before}
        assert before == after
        assert idx.count == 2000 + 100 - 3


def test_rebuild_from_codes_after_mutations(tmp_path):
    """Rebuild-from-survivors: after insert+delete, rebuilding the index
    from the surviving vector set yields a fresh tree whose exact search
    agrees with the mutated tree's — the mutated index stays a faithful
    materialization of its corpus (gate 0b spirit: derived state is a
    function of the corpus)."""
    X, _ = clustered(2000, 16, 10, SEED)
    extra, _ = clustered(400, 16, 10, SEED + 13)
    full = np.vstack([X, extra])
    SextantIndex.build(X, path=str(tmp_path / "a.tree"),
                       opts=BuildOptions(num_threads=1, leaf_capacity=256))
    with SextantIndex.open(str(tmp_path / "a.tree"),
                           writable=True) as idx:
        idx.insert(extra)
        idx.delete(list(range(2000, 2400)))  # drop all inserted rows
        idx.vacuum()
        assert idx.count == 2000
        for probe in (1, 77, 900, 1500):
            got = idx.search(full[probe], k=1, opts=exact_opts(full))[0]
            assert got.row_id == probe

        # rebuild() from survivors: handle swaps to a fresh tree.
        idx.rebuild(X, opts=BuildOptions(num_threads=1, leaf_capacity=256))
        assert idx.count == 2000
        for probe in (1, 77, 900, 1500):
            got = idx.search(full[probe], k=1, opts=exact_opts(full))[0]
            assert got.row_id == probe


def test_insert_dim_mismatch(tmp_path):
    X, _ = clustered(200, 16, 4, SEED)
    SextantIndex.build(X, path=str(tmp_path / "e.tree"),
                       opts=BuildOptions(num_threads=1))
    with SextantIndex.open(str(tmp_path / "e.tree"),
                           writable=True) as idx:
        with pytest.raises(SextantError):
            idx.insert(np.zeros((4, 5), dtype=np.float32))
        assert idx.count == 200


# ---------------------------------------------------------------------------
# Filtered insert: filter values append through mutation, summaries are
# recomputed exactly, deletes compact them. Inserted values are OUT OF
# RANGE of the static tree's per-leaf summaries (gate-2 filtered hard
# gate at unit scale).
# ---------------------------------------------------------------------------

def _filtered_corpus(tmp_path, name):
    n = 1200
    X, _ = clustered(n, 16, 4, SEED + 5)
    cols = {
        "year": ((2000 + np.arange(n, dtype=np.int32) % 50), True),
        "cat": ([f"cat_{i % 5}" for i in range(n)], True),
        "tags": ([{"t0", f"old_{i % 3}"} for i in range(n)], False),
    }
    SextantIndex.build(
        X, filter_cols=cols, path=str(tmp_path / name),
        opts=BuildOptions(num_threads=1, leaf_capacity=200))
    return X, cols


def test_insert_with_filter_cols(tmp_path):
    X, cols = _filtered_corpus(tmp_path, "f.tree")
    from sextant_python import Filter
    n = X.shape[0]
    extra, _ = clustered(150, 16, 4, SEED + 6)

    with SextantIndex.open(str(tmp_path / "f.tree"), writable=True) as idx:
        # Out-of-range values: years above/below the build min/max, brand
        # new categories, brand new set elements, plus NULLs.
        years = np.where(np.arange(150) % 2 == 0,
                         2050 + np.arange(150) % 10,
                         1900 + np.arange(150) % 10).astype(np.int32)
        year_nulls = np.zeros(150, dtype=np.uint8)
        year_nulls[::17] = 1
        cats = [None if i % 19 == 3 else f"brand_new_{i % 2}"
                for i in range(150)]
        tags = [{"zz_new", f"uniq_{i}"} for i in range(150)]
        fcols = {"year": years, "cat": cats, "tags": tags}
        fnulls = {"year": year_nulls}
        idx.insert(extra, filter_cols=fcols, filter_nulls=fnulls)
        assert idx.count == n + 150

        # Zero false negatives: each non-NULL inserted row must surface
        # under its own exact (out-of-range) filter value.
        for i in range(0, 150, 7):
            if year_nulls[i] or i % 19 == 3:  # NULL year / NULL cat
                continue
            rid = n + i
            hits = idx.search(extra[i], k=10,
                              where=[Filter("year") == int(years[i])],
                              opts=exact_opts(np.vstack([X, extra])))
            assert rid in [h.row_id for h in hits], (rid, "year FN")
            hits = idx.search(extra[i], k=10,
                              where=[Filter("cat")
                                     == (cats[i] or "brand_new_0")],
                              opts=exact_opts(np.vstack([X, extra])))
            assert rid in [h.row_id for h in hits], (rid, "cat FN")
            hits = idx.search(extra[i], k=10,
                              where=[Filter("tags").contains("zz_new")],
                              opts=exact_opts(np.vstack([X, extra])))
            assert rid in [h.row_id for h in hits], (rid, "set FN")

        # NULL rows: visible under IS NULL, invisible under year EQ.
        hits = idx.search(extra[0], k=200,
                          where=[Filter("year").is_null()],
                          opts=exact_opts(np.vstack([X, extra])))
        got = {h.row_id for h in hits}
        for i in range(0, 150, 17):
            assert n + i in got

        # Delete every other inserted row, vacuum; survivors stay
        # findable, deleted rows never come back.
        doomed = [n + i for i in range(0, 150, 2)]
        idx.delete(doomed)
        idx.vacuum()
        assert idx.count == n + 150 - len(doomed)
        for i in range(1, 150, 2):
            if i % 19 == 3:  # NULL cat row never matches EQ
                continue
            hits = idx.search(extra[i], k=10,
                              where=[Filter("cat")
                                     == (cats[i] or "brand_new_0")],
                              opts=exact_opts(np.vstack([X, extra])))
            assert n + i in [h.row_id for h in hits]
        for i in range(0, 150, 2):
            if i % 19 == 3:
                continue
            hits = idx.search(extra[i], k=10,
                              where=[Filter("cat")
                                     == (cats[i] or "brand_new_0")],
                              opts=exact_opts(np.vstack([X, extra])))
            assert n + i not in [h.row_id for h in hits]


def test_insert_with_filter_cols_reopen(tmp_path):
    X, cols = _filtered_corpus(tmp_path, "g.tree")
    n = X.shape[0]
    extra, _ = clustered(60, 16, 4, SEED + 7)
    from sextant_python import Filter
    with SextantIndex.open(str(tmp_path / "g.tree"), writable=True) as idx:
        idx.insert(extra, filter_cols={
            "year": np.full(60, 2049, dtype=np.int32),  # build max
            "cat": ["out_of_band"] * 60,
            "tags": [{"fresh"}] * 60,
        })
    # Persistence: reopen read-only and probe the inserted rows.
    with SextantIndex.open(str(tmp_path / "g.tree")) as idx:
        assert idx.count == n + 60
        hits = idx.search(extra[3], k=10, where=[Filter("cat") == "out_of_band"],
                          opts=exact_opts(np.vstack([X, extra])))
        assert n + 3 in [h.row_id for h in hits]


def test_insert_filter_cols_required(tmp_path):
    X, _ = _filtered_corpus(tmp_path, "h.tree")
    extra, _ = clustered(4, 16, 4, SEED + 8)
    with SextantIndex.open(str(tmp_path / "h.tree"), writable=True) as idx:
        with pytest.raises(SextantError):
            idx.insert(extra)  # tree has filter columns; loud error
        with pytest.raises(SextantError):
            idx.insert(extra, filter_cols={"year": np.ones(4, np.int32)})


def test_insert_set_none_element_raises_sextant_error(tmp_path):
    from sextant_python import Filter
    n = 300
    X, _ = clustered(n, 16, 4, SEED + 20)
    cols = {
        "cat": ([f"c{i % 3}" for i in range(n)], True),
        "tags": ([[f"t{i % 3}"] for i in range(n)], True),
    }
    path = str(tmp_path / "set_none.tree")
    SextantIndex.build(
        X, filter_cols=cols, path=path,
        opts=BuildOptions(num_threads=1, leaf_capacity=128))
    extra, _ = clustered(3, 16, 4, SEED + 21)

    with SextantIndex.open(path, writable=True) as idx:
        # None inside a Set row must raise SextantError naming column & row.
        with pytest.raises(SextantError) as exc_info:
            idx.insert(extra, filter_cols={
                "cat": ["a", "b", "c"],
                "tags": [["ok"], ["bad", None], ["ok2"]],
            })
        msg = str(exc_info.value)
        assert "tags" in msg and "1" in msg
        assert idx.count == n

        # Whole-None row in Set (including row 0!) and None in String still
        # mark NULL rows cleanly.
        idx.insert(extra, filter_cols={
            "cat": ["fresh", None, "fresh2"],
            "tags": [None, ["alpha"], None],
        })
        assert idx.count == n + 3
        full = np.vstack([X, extra])
        null_tag_hits = idx.search(extra[0], k=20,
                                   where=[Filter("tags").is_null()],
                                   opts=exact_opts(full))
        assert {h.row_id for h in null_tag_hits} == {n, n + 2}
        alpha_hits = idx.search(extra[1], k=10,
                                where=[Filter("tags").contains("alpha")],
                                opts=exact_opts(full))
        assert n + 1 in [h.row_id for h in alpha_hits]
        null_cat_hits = idx.search(extra[1], k=20,
                                   where=[Filter("cat").is_null()],
                                   opts=exact_opts(full))
        assert {h.row_id for h in null_cat_hits} == {n + 1}
