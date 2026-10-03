import numpy as np
import pytest

from sextant_python import SearchOptions
from conftest import brute_force_topk

# adaptive_w_gap=0 disables the shortlist cut: the cut can return >k ids
# and reorder near ties, which would break exact batch-vs-single parity.
OPTS = SearchOptions(n_probe=64, n_probe_ln=64, rerank=1, adaptive_w_gap=0,
                     int8_scan=0)


def test_batch_matches_single_query(idx, corpus):
    rng = np.random.default_rng(11)
    qs = corpus[rng.choice(len(corpus), 8, replace=False)]
    batch = idx.search(qs, k=10, opts=OPTS)
    assert len(batch) == 8
    for i, q in enumerate(qs):
        single = idx.search(q, k=10, opts=OPTS)
        b_ids = [h.row_id for h in batch[i]]
        s_ids = [h.row_id for h in single]
        assert b_ids == s_ids, (
            f"query {i}: batch {b_ids} != single {s_ids}")
        for hb, hs in zip(batch[i], single):
            assert hb.distance == pytest.approx(hs.distance, abs=1e-4)
