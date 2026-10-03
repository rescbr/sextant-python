import numpy as np
import pytest

from sextant_python import SextantIndex, BuildOptions, SearchOptions, Filter, SextantError
from conftest import brute_force_topk, exact_opts


def test_build_open_close(tmp_path, corpus):
    idx = SextantIndex.build(corpus[:100], path=str(tmp_path / "t.tree"))
    assert idx.dim == 32
    assert idx.count == 100
    assert len(idx.uuid) == 32
    assert idx.metric == "l2sq"
    assert idx.code_size > 0
    idx.close()
    with pytest.raises(SextantError):
        idx.dim
    # reopen from disk
    with SextantIndex.open(str(tmp_path / "t.tree")) as idx2:
        assert idx2.count == 100


def test_search_shape_and_order(idx, corpus):
    q = corpus[10]
    hits = idx.search(q, k=10)
    assert len(hits) <= 10
    dists = [h.distance for h in hits]
    assert dists == sorted(dists)
    assert all(0 <= h.row_id < idx.count for h in hits)
    assert all(isinstance(h.row_id, int) for h in hits)


def test_exhaustive_exact_on_tiny(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 16)).astype(np.float32)
    with SextantIndex.build(X, path=str(tmp_path / "tiny.tree"),
                            opts=BuildOptions(num_threads=1,
                                              leaf_capacity=50)) as idx:
        opts = exact_opts(X)
        for i in (0, 57, 199):
            got = [h.row_id for h in idx.search(X[i], k=10, opts=opts)]
            assert got == brute_force_topk(X, X[i], 10)  # recall 1.0
        plain = SearchOptions(exhaustive=1, rerank=1)
        for i in (0, 57, 199):
            got = [h.row_id for h in idx.search(X[i], k=10, opts=plain)]
            assert got[0] == i
            # decoded-distance ranking ceiling: 16B codes on random data
            assert len(set(got) & set(brute_force_topk(X, X[i], 10))) >= 6
