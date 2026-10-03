import numpy as np
import pytest

from sextant_python import SextantIndex, BuildOptions, SearchOptions, SextantError
from conftest import EXHAUSTIVE


def test_bad_quantizer(tmp_path):
    X = np.zeros((10, 8), dtype=np.float32)
    with pytest.raises(SextantError) as ei:
        SextantIndex.build(X, path=str(tmp_path / "x.tree"),
                           opts=BuildOptions(quantizer="nonsense"))
    assert str(ei.value)  # message present


def test_bad_metric():
    with pytest.raises(SextantError):
        BuildOptions(metric="cosine")._apply(None)


def test_wrong_dim_query(idx, corpus):
    with pytest.raises(SextantError):
        idx.search(np.zeros(31, dtype=np.float32), k=5)
    with pytest.raises(SextantError):
        idx.search(np.zeros((2, 31), dtype=np.float32), k=5)


def test_threads_property(idx):
    cur = idx.threads
    assert cur >= 1
    idx.threads = 2
    assert idx.threads == 2
    idx.threads = cur
