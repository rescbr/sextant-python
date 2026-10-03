import os
from pathlib import Path

import pytest

_FALLBACK = Path("/home/rescbr/Projects/sextant-workspace/"
                 "sextant-engine/build-capi/libsextant_c.so")

if not os.environ.get("SEXTANT_LIB"):
    if _FALLBACK.exists():
        os.environ["SEXTANT_LIB"] = str(_FALLBACK)
    else:
        pytest.exit(
            "sextant-python tests need the engine library: set SEXTANT_LIB to "
            "libsextant_c.so (build it from sextant-engine), or place it at "
            f"{_FALLBACK}. No engine, no tests.", returncode=4)

import numpy as np

from sextant_python import (SextantIndex, BuildOptions, SearchOptions, Filter,
                            SextantError)

SEED = 42


def brute_force_topk(X, q, k, mask=None):
    """Ground-truth top-k row ids by squared L2."""
    d = ((X - q) ** 2).sum(axis=1)
    if mask is not None:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return []
        order = idx[np.argsort(d[idx], kind="stable")[:k]]
        return [int(i) for i in order]
    return [int(i) for i in np.argsort(d, kind="stable")[:k]]


@pytest.fixture(scope="session")
def corpus():
    rng = np.random.default_rng(SEED)
    return rng.standard_normal((5000, 32)).astype(np.float32)


@pytest.fixture(scope="session")
def idx(tmp_path_factory, corpus):
    """One shared index per session: 5000x32, leaf_capacity=256 so several
    leaves exist, single build thread (multithreaded builds are
    nondeterministic in tree bytes — never assert byte-identical trees)."""
    d = tmp_path_factory.mktemp("idx")
    ix = SextantIndex.build(corpus, path=str(d / "main.tree"),
                            opts=BuildOptions(num_threads=1, leaf_capacity=256))
    yield ix
    ix.close()


EXHAUSTIVE = SearchOptions(exhaustive=1, rerank=1)


def exact_opts(X):
    """Exhaustive + exact rerank: bit-equal ordering parity with brute-force
    L2 (decoded-distance ranking alone is lossy: default 16B codes on
    random 32-dim data cap decoded recall@10 at ~0.85)."""
    return SearchOptions(exhaustive=1, rerank=1, exact_rerank_base=X)
