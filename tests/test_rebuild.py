import os

import numpy as np
import pytest

from sextant_python import (SextantIndex, BuildOptions, SearchOptions,
                            Filter, SextantError)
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


def test_rebuild_requires_filter_cols_and_allows_explicit_drop(tmp_path):
    rng = np.random.default_rng(11)
    X = rng.standard_normal((120, 16)).astype(np.float32)
    lang = ["en" if i % 2 == 0 else "ja" for i in range(120)]
    year = np.arange(2000, 2120, dtype=np.int32)
    path = str(tmp_path / "filt.tree")
    opts = BuildOptions(num_threads=1, leaf_capacity=64)

    with SextantIndex.build(X, filter_cols={"lang": lang, "year": year},
                            path=path, opts=opts) as idx:
        with pytest.raises(SextantError, match="filter_cols"):
            idx.rebuild(X, opts=opts)
        # Old handle stays open with original schema intact.
        assert idx.columns == {"lang": "string", "year": "int32"}
        assert len(idx.search(X[0], k=3, where=[Filter("lang") == "en"],
                              opts=exact_opts(X))) == 3

        # Passing filter_cols succeeds and keeps the schema.
        idx.rebuild(X, filter_cols={"lang": lang, "year": year}, opts=opts)
        assert idx.columns == {"lang": "string", "year": "int32"}

        # Explicitly empty dict drops filter columns.
        idx.rebuild(X, filter_cols={}, opts=opts)
        assert idx.columns == {}

    # Also enforced when opened from disk.
    with SextantIndex.open(path) as idx2:
        with pytest.raises(SextantError, match="filter_cols"):
            idx2.rebuild(X, opts=opts)
        assert idx2.columns == {"lang": "string", "year": "int32"}


def test_rebuild_requires_payload(tmp_path):
    rng = np.random.default_rng(12)
    X = rng.standard_normal((100, 16)).astype(np.float32)
    pay = [f"doc-{i}".encode() for i in range(100)]
    new_pay = [f"v2-{i}".encode() for i in range(100)]
    lang = ["en" if i % 2 == 0 else "ja" for i in range(100)]
    path = str(tmp_path / "pay.tree")
    opts = BuildOptions(num_threads=1, leaf_capacity=64)

    with SextantIndex.build(X, filter_cols={"lang": lang}, payload=pay,
                            path=path, opts=opts) as idx:
        # Omitting both filter_cols and payload raises and keeps old handle.
        with pytest.raises(SextantError, match="filter_cols.*payload"):
            idx.rebuild(X, opts=opts)
        assert idx.fetch_payload(0) == b"doc-0"

        # Supplying filter_cols but omitting payload still raises.
        with pytest.raises(SextantError, match="payload"):
            idx.rebuild(X, filter_cols={"lang": lang}, opts=opts)
        assert idx.fetch_payload(0) == b"doc-0"

        # Supplying both succeeds.
        idx.rebuild(X, filter_cols={"lang": lang}, payload=new_pay, opts=opts)
        assert idx.fetch_payload(0) == b"v2-0"

    # Opened payload-bearing tree from disk also rejects omitted payload.
    with SextantIndex.open(path) as idx2:
        with pytest.raises(SextantError, match="payload"):
            idx2.rebuild(X, filter_cols={"lang": lang}, opts=opts)
        assert idx2.fetch_payload(0) == b"doc-0"


def test_rebuild_preserves_writable_mode(tmp_path):
    rng = np.random.default_rng(13)
    X = rng.standard_normal((200, 16)).astype(np.float32)
    extra = rng.standard_normal((20, 16)).astype(np.float32)
    path = str(tmp_path / "rw.tree")
    opts = BuildOptions(num_threads=1, leaf_capacity=64)

    # Read-only handle stays read-only after rebuild.
    with SextantIndex.build(X, path=path, opts=opts) as ro:
        ro.rebuild(X, opts=opts)
        with pytest.raises(SextantError):
            ro.insert(extra)

    # Writable handle stays writable after rebuild (insert/delete/vacuum work).
    with SextantIndex.open(path, writable=True) as rw:
        rw.rebuild(X, opts=opts)
        assert rw.count == 200
        rw.insert(extra)
        assert rw.count == 220
        rw.delete([0, 1])
        rw.vacuum()
        assert rw.count == 218
