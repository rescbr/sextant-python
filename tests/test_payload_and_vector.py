import numpy as np
import pytest

from sextant_python import SextantIndex, BuildOptions, SearchOptions
from conftest import exact_opts

BLOB = bytes(range(100))


def _payload(n):
    return [b"alpha", b"", BLOB] + [f"row-{i}".encode() for i in range(3, n)]


@pytest.fixture(scope="module")
def pidx(tmp_path_factory):
    rng = np.random.default_rng(5)
    X = rng.standard_normal((300, 16)).astype(np.float32)
    d = tmp_path_factory.mktemp("pay")
    idx = SextantIndex.build(X, path=str(d / "p.tree"), payload=_payload(300),
                             opts=BuildOptions(num_threads=1,
                                               leaf_capacity=64))
    yield idx, X
    idx.close()


def test_fetch_payload_exact(pidx):
    idx, X = pidx
    for rid in (0, 1, 2, 17, 299):
        idx.search(X[rid], k=5, opts=exact_opts(X))
        assert idx.fetch_payload(rid) == _payload(300)[rid]


def test_fetch_vector_lossy(pidx):
    """Stored codes are heavily compressed (16B per 16-dim vector ≈ 4
    bits/dim): measured max abs error on this fixture is ~0.5 on
    unit-scale coordinates. Gate at a loose 0.6 absolute (with correlation
    sanity) rather than the ~1e-2 relative that fp16 codes would give."""
    idx, X = pidx
    for rid in (0, 42, 150):
        idx.search(X[rid], k=5, opts=exact_opts(X))
        v = idx.fetch_vector(rid)
        assert v.shape == (idx.dim,)
        assert np.abs(v - X[rid]).max() < 0.6
        assert np.corrcoef(v, X[rid])[0, 1] > 0.9


def test_fetch_before_search_works(pidx):
    """Fetch is addressed by row_id — it works on a freshly-opened index
    with no search performed (no search-side location state exists)."""
    idx, X = pidx
    fresh = SextantIndex.open(idx.path)
    try:
        assert fresh.fetch_payload(0) == _payload(300)[0]
        v = fresh.fetch_vector(0)
        assert np.abs(v - X[0]).max() < 0.6
    finally:
        fresh.close()
