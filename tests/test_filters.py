import numpy as np
import pytest

from sextant_python import SextantIndex, BuildOptions, SearchOptions, Filter
from conftest import brute_force_topk, exact_opts

N, DIM = 900, 16
LANGS = ["en", "ja", "xx"]


def _data():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((N, DIM)).astype(np.float32)
    lang = [LANGS[i % 3] for i in range(N)]
    year = np.arange(1990, 1990 + N, dtype=np.int32)
    active = (rng.random(N) > 0.5).astype(np.uint8)
    tags = [[LANGS[(i + j) % 3] for j in range(i % 3)] for i in range(N)]
    return X, lang, year, active, tags


@pytest.fixture(scope="module")
def fidx(tmp_path_factory):
    X, lang, year, active, tags = _data()
    d = tmp_path_factory.mktemp("filt")
    idx = SextantIndex.build(
        X, path=str(d / "f.tree"),
        filter_cols={"lang": lang, "year": year, "active": active,
                     "tags": tags},
        opts=BuildOptions(num_threads=1, leaf_capacity=128))
    yield idx, X, lang, year, active, tags
    idx.close()


def _ids(idx, X, q, where, k=10):
    # exact_rerank_base makes ranking parity with brute force exact;
    # decoded ranking alone reorders near-ties (lossy codes).
    return [h.row_id for h in idx.search(q, k=k, where=where,
                                         opts=exact_opts(X))]


def test_columns_property(fidx):
    idx, *_ = fidx
    cols = idx.columns
    assert cols == {"lang": "string", "year": "int32", "active": "bool",
                    "tags": "set"}


def test_string_eq(fidx):
    idx, X, lang, *_ = fidx
    mask = np.array([s == "ja" for s in lang])
    got = _ids(idx, X, X[5], [Filter("lang") == "ja"])
    exp = brute_force_topk(X, X[5], 10, mask)
    assert got == exp
    assert all(lang[r] == "ja" for r in got)


def test_rare_value_unique_string(tmp_path_factory):
    X, lang, year, active, tags = _data()
    lang = list(lang)
    lang[42] = "solo"
    d = tmp_path_factory.mktemp("rare")
    with SextantIndex.build(
            X, path=str(d / "r.tree"),
            filter_cols={"lang": lang},
            opts=BuildOptions(num_threads=1, leaf_capacity=128)) as idx:
        got = _ids(idx, X, X[42], [Filter("lang") == "solo"], k=3)
        # near-dup neighbors may share the top, but 42 itself must be there
        assert 42 in got
        assert all(lang[r] == "solo" for r in got)


def test_year_range_and_between(fidx):
    idx, X, lang, year, *_ = fidx
    got = _ids(idx, X, X[9], [Filter("year") >= 1990 + 400], k=10)
    exp = brute_force_topk(X, X[9], 10, year >= 1990 + 400)
    assert got == exp
    lo, hi = 1990 + 100, 1990 + 300
    got = _ids(idx, X, X[9], [Filter("year").between(lo, hi)], k=10)
    exp = brute_force_topk(X, X[9], 10, (year >= lo) & (year <= hi))
    assert got == exp


def test_bool_and_conjunction(fidx):
    idx, X, lang, year, active, tags = fidx
    got = _ids(idx, X, X[1],
               [Filter("lang") == "en", Filter("active") == 1], k=10)
    mask = np.array([s == "en" for s in lang]) & (active == 1)
    assert got == brute_force_topk(X, X[1], 10, mask)


def test_empty_result(fidx):
    idx, X, *_ = fidx
    hits = idx.search(X[0], k=10, where=[Filter("year") == 12345],
                      opts=SearchOptions(exhaustive=1, rerank=1))
    assert hits == []


def test_neq_and_in(fidx):
    idx, X, lang, year, *_ = fidx
    mask = np.array([s != "ja" for s in lang])
    got = _ids(idx, X, X[2], [Filter("lang") != "ja"], k=10)
    assert got == brute_force_topk(X, X[2], 10, mask)
    got = _ids(idx, X, X[2], [Filter("lang").in_(["ja", "xx"])], k=10)
    mask = np.array([s in ("ja", "xx") for s in lang])
    assert got == brute_force_topk(X, X[2], 10, mask)


def test_set_column_contains(fidx):
    idx, X, lang, year, active, tags = fidx
    mask = np.array(["en" in row for row in tags])
    got = _ids(idx, X, X[0], [Filter("tags").contains("en")], k=10)
    assert got == brute_force_topk(X, X[0], 10, mask)
    got = _ids(idx, X, X[0], [Filter("tags").contains_any(["ja"])], k=10)
    mask = np.array([("ja" in row) for row in tags])
    assert got == brute_force_topk(X, X[0], 10, mask)
