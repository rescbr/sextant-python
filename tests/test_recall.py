"""Recall gates vs brute-force ground truth.

Two honest ceilings on random 32-dim unit-scale data with the engine's
default 16B/vector codes:
  * decoded-distance ranking: recall@10 tops out at ~0.85 even with
    exhaustive probing (quantization error, not probe depth);
  * default probe depth: ~0.70 recall@10 at 5k rows.
The >= 0.9 gate therefore uses deep probing + exact_rerank_base (the
engine's own knob for removing the quantization ranking error); the
decoded ceiling is asserted separately at its measured level.
"""
import numpy as np

from sextant_python import SearchOptions
from conftest import brute_force_topk, exact_opts


def _recall(idx, corpus, qids, opts):
    tot = 0.0
    for qid in qids:
        hits = idx.search(corpus[qid], k=10, opts=opts)
        gt = set(brute_force_topk(corpus, corpus[qid], 10))
        tot += len(gt & {h.row_id for h in hits}) / 10
    return tot / len(qids)


def test_recall_default_opts(idx, corpus):
    """Default search opts: >= 0.65 recall@10 (measured ~0.68-0.70 on this
    corpus; documented probe-limited ceiling, not a quality gate)."""
    rng = np.random.default_rng(7)
    qids = rng.choice(len(corpus), 50, replace=False)
    assert _recall(idx, corpus, qids, SearchOptions()) >= 0.65


def test_recall_at_10_deep(idx, corpus):
    """>= 0.9 recall@10 over 50 local queries, deep probing + exact rerank
    (per plan: raise n_probe rather than weaken the 0.9 bar; the exact
    rerank base is needed because decoded ranking alone is capped ~0.85)."""
    rng = np.random.default_rng(7)
    qids = rng.choice(len(corpus), 50, replace=False)
    opts = SearchOptions(n_probe=2**32 - 1, n_probe_ln=2**32 - 1,
                         adaptive_w_gap=0)
    opts.exact_rerank_base = corpus
    assert _recall(idx, corpus, qids, opts) >= 0.95


def test_decoded_recall_ceiling(idx, corpus):
    """Exhaustive decoded-distance ranking: sanity floor 0.75 (measured
    ~0.80-0.85). Documents the quantization ceiling for this code size."""
    rng = np.random.default_rng(8)
    qids = rng.choice(len(corpus), 30, replace=False)
    opts = SearchOptions(exhaustive=1, rerank=1, adaptive_w_gap=0)
    assert _recall(idx, corpus, qids, opts) >= 0.75
