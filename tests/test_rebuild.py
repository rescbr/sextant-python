import os

import numpy as np
import pytest

from sextant_python import SextantIndex, BuildOptions, SearchOptions
from conftest import exact_opts


def test_rebuild(tmp_path):
    rng = np.random.default_rng(9)
    old = rng.standard_normal((2000, 16)).astype(np.float32)
    extra = rng.standard_normal((1000, 16)).astype(np.float32)
    new = np.vstack([old, extra])  # superset incl. the original

    path = str(tmp_path / "r.tree")
    idx = SextantIndex.build(old, path=path,
                             opts=BuildOptions(num_threads=1,
                                               leaf_capacity=256))
    old_uuid = idx.uuid
    before_bytes = open(path, "rb").read()
    assert idx.count == 2000

    idx.rebuild(new, opts=BuildOptions(num_threads=1, leaf_capacity=256))

    # handle swapped, new data visible
    assert idx.count == 3000
    assert idx.uuid != old_uuid
    hit = idx.search(extra[7], k=1, opts=exact_opts(new))[0]
    assert abs(hit.distance) < 1e-3  # a vector only in the new data
    assert 2000 <= hit.row_id < 3000

    # original file untouched on disk; new file elsewhere
    assert open(path, "rb").read() == before_bytes
    assert idx.path != path
    assert os.path.exists(idx.path)
    idx.close()


def test_rebuild_failure_keeps_old(tmp_path):
    rng = np.random.default_rng(10)
    X = rng.standard_normal((100, 16)).astype(np.float32)
    with SextantIndex.build(X, path=str(tmp_path / "keep.tree"),
                            opts=BuildOptions(num_threads=1)) as idx:
        from sextant_python import SextantError
        with pytest.raises(SextantError):
            idx.rebuild(np.zeros((10, 5), dtype=np.float32))  # wrong dim
        assert idx.count == 100  # old handle still usable
        assert len(idx.search(X[0], k=3, opts=exact_opts(X))) == 3
