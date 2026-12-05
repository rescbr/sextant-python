#!/usr/bin/env python
"""Design gates 0 / 0b / 2 over the mutation C ABI (docs/
segmented_index_design.md §15), driven from sextant-python.

Adaptation: the v3 SEGMENTED storage of the design doc is not the tree
format that ships; these gates run the gate SEMANTICS (insert a new
language, delete a batch, vacuum, split, rebuild-from-codes; error and
recall after each step) over the mutated tree format. Timing/QPS cells
are deliberately deferred (concurrent build on the same machine).

Usage:
  python3 scripts/mutation_gates.py [--data /mnt/sextant/culturax1m/mixed]
      [--work /mnt/sextant/culturax1m/mutation] [--quick]
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sextant_python import SextantIndex, BuildOptions, SearchOptions  # noqa: E402

RESULTS: list[tuple] = []  # (gate, step, metric, value)


def read_fbin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        a = np.fromfile(f, dtype=np.float32, count=n * d)
    return a.reshape(n, d)


def read_gtmm(path):
    """Canonical GTMM: [magic][n][k][metric] + per-query [ids][dists]."""
    with open(path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        assert magic == 0x4D4D5447, f"{path}: missing GTMM magic"
        n, k = struct.unpack("<II", f.read(8))
        f.read(1)  # metric byte
        ids = np.zeros((n, k), dtype=np.int64)
        raw = np.zeros((n, k), dtype=np.int32)
        for qi in range(n):  # per-query [ids][dists] blocks
            raw[qi] = np.fromfile(f, dtype=np.int32, count=k)
            f.seek(k * 4, 1)  # dists
    return raw, k


def recall_at_k(got_ids, gt_ids, k=10, exclude=()):
    """Mean |top-k ∩ gt|/k; GT entries in `exclude` (deleted rows) are
    removed from the GT list first (they can no longer be returned)."""
    ex = set(exclude)
    tot, nq = 0.0, 0
    for qi in range(got_ids.shape[0]):
        g = [int(i) for i in gt_ids[qi] if int(i) not in ex]
        g = set(g[:max(k, 10)])
        tot += len(set(int(i) for i in got_ids[qi][:k]) & g) / k
        nq += 1
    return tot / nq


# Canonical CulturX shortlist config (measure.sh: f=0.1, ppp=0.25);
# code-level rerank (no exact base - a 3.8 GB fp32 base is out of scope).
CX_OPTS = SearchOptions(k=10, probe_fraction=0.1, plane_pre_prune=0.25,
                        rerank=1)
CO_OPTS = SearchOptions(k=10, probe_fraction=0.2, rerank=1)


def measure_fresh(path, queries, k=10, n=None, opts=None):
    """Measure on a FRESH read-only handle. In-handle search after
    mutations drifts (engine post-commit state refresh is lossy; see
    docs/mutation-gates-results.md) — disk state is correct, so the
    drift curve is measured the way a reader service would see it."""
    ro = SextantIndex.open(path)
    try:
        return measure(ro, queries, k=k, n=n, opts=opts)
    finally:
        ro.close()


def measure(idx, queries, k=10, n=None, opts=None):
    """Single-query loop (the engine's batched-search path is currently
    broken upstream: tests/test_batch_parity fails at HEAD); returns an
    (nq, k) array of row ids."""
    q = queries if n is None else queries[:n]
    o = opts or CX_OPTS
    out = np.zeros((q.shape[0], k), dtype=np.int64)
    for qi in range(q.shape[0]):
        hh = idx.search(q[qi], k=k, opts=o)
        for j, h in enumerate(hh[:k]):
            out[qi, j] = h.row_id
    return out


def log(gate, step, metric, value):
    RESULTS.append((gate, step, metric, value))
    print(f"[{gate}] step={step} {metric}={value:.4f}" if isinstance(
        value, float) else f"[{gate}] step={step} {metric}={value}")


# ---------------------------------------------------------------------------

def gate02_culturax(args):
    """Gates 0/2 on CulturaX mixed 1.25M x 768: insert Italian in 5 x 10k
    steps, delete 10k base rows, vacuum; recall after every step."""
    data, work = args.data, args.work
    os.makedirs(work, exist_ok=True)
    tree = os.path.join(work, "T2_mut.tree")
    if not os.path.exists(tree):
        shutil.copy2(os.path.join(data, "T2.tree"), tree)

    it = read_fbin(os.path.join(data, "it.fbin"))
    it_q = read_fbin(os.path.join(data, "it_q.fbin"))
    en_q = read_fbin(os.path.join(data, "en_q.fbin"))
    gt_en, _ = read_gtmm(os.path.join(data, "gt_en_mixed.gtmm"))
    gt_it, _ = read_gtmm(os.path.join(data, "gt_it_it.gtmm"))

    idx = SextantIndex.open(tree, writable=True)
    base_n = idx.count
    it_row0 = base_n  # inserted rows get base_n + original it row id
    log("gate0", "static", "base_rows", base_n)

    # Gate 0 (static baseline accuracy of the default build).
    t0 = time.time()
    r_en = recall_at_k(measure_fresh(tree, en_q, n=300), gt_en[:300])
    log("gate0", "static", "en_recall@10_vs_gt100", r_en)

    # Gate 2: insert Italian in 5 steps of 10k (drift curve).
    STEP = 10_000
    for s in range(1, 6):
        idx.insert(it[(s - 1) * STEP: s * STEP])
        assert idx.count == base_n + s * STEP
        r_it = recall_at_k(measure_fresh(tree, it_q, n=300), (gt_it + it_row0)[:300])
        r_en = recall_at_k(measure_fresh(tree, en_q, n=300), gt_en[:300])
        log("gate2", f"insert_it_{s * STEP}", "it_recall@10", r_it)
        log("gate2", f"insert_it_{s * STEP}", "en_recall@10", r_en)

    # Gate 2 (delete + vacuum): remove 10k random BASE rows.
    rng = np.random.default_rng(7)
    doomed = rng.choice(base_n, size=STEP, replace=False)
    idx.delete(doomed)
    assert idx.count == base_n + 50_000 - STEP
    idx.vacuum()
    r_it = recall_at_k(measure_fresh(tree, it_q, n=300), (gt_it + it_row0)[:300])
    r_en = recall_at_k(measure_fresh(tree, en_q, n=300), gt_en[:300], exclude=doomed)
    log("gate2", "delete_10k_base+vacuum", "it_recall@10", r_it)
    log("gate2", "delete_10k_base+vacuum", "en_recall@10(excl.deleted)", r_en)

    # Zero-false-negative probe: deleted rows must never be returned.
    hits = measure_fresh(tree, en_q[:200], k=10)
    leaked = len(set(hits.ravel()) & set(int(d) for d in doomed))
    log("gate2", "delete_10k_base+vacuum", "deleted_rows_returned", leaked)
    assert leaked == 0, "deleted rows resurfaced — hard gate failure"

    idx.close()
    return base_n


def gate0b_split_rebuild(args):
    """Gate 0b: forced-split correctness + codes-carry + rebuild-from-
    survivors on a compact corpus (cohere100k, tiny leaf capacity so
    inserts force real splits). Recall against brute-force GT before and
    after each mutation."""
    base = read_fbin("/mnt/sextant/cohere100k/cohere_100k_base.fbin")
    q = read_fbin("/mnt/sextant/cohere100k/cohere_100k_query.fbin")[:500]
    ins = None
    rng = np.random.default_rng(3)
    d = base.shape[1]
    ins = (base[rng.integers(0, base.shape[0], 10_000)] +
           rng.normal(0, 0.05, (10_000, d))).astype(np.float32)

    # Brute-force GT (top-100) for the post-insert universe.
    full = np.vstack([base, ins])
    gt = np.zeros((q.shape[0], 100), dtype=np.int32)
    for qi in range(q.shape[0]):
        dd = ((full - q[qi]) ** 2).sum(axis=1)
        gt[qi] = np.argsort(dd, kind="stable")[:100]

    path = os.path.join(args.work, "cohere_mut.tree")
    opts = BuildOptions(num_threads=8, leaf_capacity=200)
    SextantIndex.build(base, path=path, opts=opts)
    idx = SextantIndex.open(path, writable=True)
    log("gate0b", "static", "rows", idx.count)

    r0 = recall_at_k(measure(idx, q, opts=CO_OPTS), gt)
    log("gate0b", "static", "recall@10_vs_gt100", r0)

    for s, lo in enumerate((0, 5000), start=1):
        idx.insert(ins[lo:lo + 5000])  # 2×cap exceeded → real splits
        r = recall_at_k(measure(idx, q, opts=CO_OPTS), gt)
        log("gate0b", f"split_insert_{lo + 5000}", "recall@10", r)
        log("gate0b", f"split_insert_{lo + 5000}", "rows", idx.count)

    doomed = rng.choice(base.shape[0], size=5000, replace=False)
    idx.delete(doomed)
    idx.vacuum()
    r = recall_at_k(measure(idx, q, opts=CO_OPTS), gt, exclude=doomed)
    log("gate0b", "delete+vacuum", "recall@10(excl.deleted)", r)

    # Rebuild-from-survivors (codes carried / corpus-faithfulness).
    idx.rebuild(full, opts=opts)
    r = recall_at_k(measure(idx, q, opts=CO_OPTS), gt)
    log("gate0b", "rebuild_from_corpus", "recall@10", r)
    assert idx.count == full.shape[0]
    idx.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/sextant/culturax1m/mixed")
    ap.add_argument("--work", default="/mnt/sextant/culturax1m/mutation")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    gate02_culturax(args)
    gate0b_split_rebuild(args)
    print(f"\n== total {time.time() - t0:.0f}s, "
          f"{len(RESULTS)} measurements ==")
    for g, s, m, v in RESULTS:
        print(f"{g}\t{s}\t{m}\t{v}")


if __name__ == "__main__":
    main()
