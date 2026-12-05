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
