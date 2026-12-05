#!/usr/bin/env python
"""Gate 2 FILTERED cell (docs/segmented_index_design.md §15 gate 2):
filtered search after the mutation has ZERO false negatives against
ground truth on the swept path — inserts carry filter values OUT OF
RANGE of the static tree's per-leaf summaries (new categories, values
outside the build-time min/max), and every inserted row that matches its
own predicate must be found by a normal (non-exhaustive, probe-budgeted)
filtered search.

Also asserts the summary/cardinality machinery does not under-propose:
the engine's "summary-pruned DFS visited zero leaves" freshness-fallback
warning must never fire, and per-leaf summaries must propose the leaves
holding inserted values.

Data: /mnt/sextant/cohere100k (1M-free scale; the CulturaX T2 corpus has
no filter columns). Synthetic filter columns are added at build time and
the inserted rows get deliberately out-of-range values.

Usage:
  SEXTANT_LIB=<...>/libsextant_c.so python3 scripts/filtered_mutation_gate.py \
      [--data /mnt/sextant/cohere100k] [--work /mnt/sextant/cohere100k/filtered-mutation]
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
from sextant_python import (SextantIndex, BuildOptions, SearchOptions,  # noqa: E402
                            Filter)

RESULTS: list[tuple] = []
survivor_ids_global = None


def read_fbin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        a = np.fromfile(f, dtype=np.float32, count=n * d)
    return a.reshape(n, d)


def log(step, metric, value):
    RESULTS.append((step, metric, value))
    print(f"[gate2-filtered] step={step} {metric}={value:.4f}" if isinstance(
        value, float) else f"[gate2-filtered] step={step} {metric}={value}",
        flush=True)


# Swept-path search opts: same probe discipline as the canonical
# cohere100k cell (f=0.2, code-level rerank). NOT exhaustive — the gate
# is about the proposal path.
SWEEP_OPTS = SearchOptions(k=10, probe_fraction=0.2, rerank=1)


class WarnCapture:
    """Count engine freshness-fallback warnings on stderr."""

    def __init__(self):
        self.count = 0

    def __enter__(self):
        # The engine logs to stderr via spdlog; pytest-style capture is
        # not available here, so scan a dup'ed fd.
        self._saved = os.dup(2)
        self._tmp = tempfile.TemporaryFile(mode="w+")
        os.dup2(self._tmp.fileno(), 2)
        return self

    def __exit__(self, *exc):
        sys.stderr.flush()
        os.dup2(self._saved, 2)
        os.close(self._saved)
        self._tmp.seek(0)
        self.count = self._tmp.read().count("visited zero leaves")
        self._tmp.close()
        return False



def self_recall(idx, vectors, values, ids, sample=1500, rng=None):
    """Zero-FN probe: each sampled inserted row (row id from `ids`)
    queried with its own vector under EQ on its exact (out-of-range)
    value must surface in top-10. Returns (hits, checked)."""
    rng = rng or np.random.default_rng(0)
    idxs = rng.choice(len(vectors), size=min(sample, len(vectors)),
                      replace=False)
    hits = 0
    checked = 0
    for i in idxs:
        rid = int(ids[i])
        got = idx.search(vectors[i], k=10, where=[Filter("bucket")
                                                  == int(values[i])],
                         opts=SWEEP_OPTS)
        checked += 1
        if rid in [h.row_id for h in got]:
            hits += 1
        else:
            # Distance-0 row missed → false negative on the swept path.
            print(f"  FN: row {rid} (bucket={values[i]}) not proposed; "
                  f"got {ids}")
    return hits, checked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/sextant/cohere100k")
    ap.add_argument("--work",
                    default="/mnt/sextant/cohere100k/filtered-mutation")
    ap.add_argument("--insert-total", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--check-per-step", type=int, default=400)
    ap.add_argument("--delete-count", type=int, default=2000)
    args = ap.parse_args()

    base = read_fbin(os.path.join(args.data, "cohere_100k_base.fbin"))
    n, dim = base.shape
    print(f"corpus: {n} x {dim}", flush=True)

    tree = os.path.join(args.work, "base_filtered.tree")
    os.makedirs(args.work, exist_ok=True)
    rng = np.random.default_rng(7)

    if not os.path.exists(tree):
        # Static build with synthetic filter columns (build-time ranges:
        # bucket 0..9, lang l0..l4, tag set {t0,t1}).
        buckets = rng.integers(0, 10, size=n).astype(np.int32)
        langs = [f"l{i % 5}" for i in range(n)]
        tags = [{"t0", f"t{i % 2}"} for i in range(n)]
        t0 = time.time()
        SextantIndex.build(base, path=tree,
                           filter_cols={"bucket": buckets, "lang": langs,
                                        "tags": tags},
                           opts=BuildOptions(num_threads=8,
                                             leaf_capacity=1000))
        print(f"build: {time.time() - t0:.0f}s", flush=True)

    # Inserted rows: OUT OF RANGE of every static summary.
    total = args.insert_total
    ins = read_fbin(os.path.join(args.data, "cohere_100k_query.fbin"))
    if ins.shape[0] < total:
        reps = int(np.ceil(total / ins.shape[0]))
        ins = np.tile(ins, (reps, 1))[:total]
    else:
        ins = ins[:total]
    ins += rng.normal(0, 0.01, size=ins.shape).astype(np.float32)
    ins_buckets = (100 + rng.integers(0, 10, size=total)).astype(np.int32)
    ins_langs = [f"newlang_{i % 3}" for i in range(total)]
    ins_tags = [{"zz_new", f"uniq_{i}"} for i in range(total)]

    with WarnCapture() as w:
        with SextantIndex.open(tree, writable=True) as idx:
            assert idx.count == n
            log("static", "count", idx.count)

            rid_base = n
            step = total // args.steps
            for s in range(args.steps):
                lo, hi = s * step, min((s + 1) * step, total)
                idx.insert(ins[lo:hi],
                           filter_cols={"bucket": ins_buckets[lo:hi],
                                        "lang": ins_langs[lo:hi],
                                        "tags": ins_tags[lo:hi]})
                assert idx.count == rid_base + hi
                log(f"insert+{hi}", "count", idx.count)
                hits, checked = self_recall(
                    idx, ins[lo:hi], ins_buckets[lo:hi],
                    np.arange(rid_base + lo, rid_base + hi),
                    sample=args.check_per_step, rng=rng)
                recall = hits / checked if checked else 1.0
                log(f"insert+{hi}", "inserted_zeroFN_recall", recall)
                log(f"insert+{hi}", "fn_rows", checked - hits)

            # Delete a mix of inserted rows and base rows; vacuum.
            del_ins = rid_base + rng.choice(total, size=args.delete_count // 2,
                                            replace=False)
            del_base = rng.choice(n, size=args.delete_count // 2,
                                  replace=False)
            print("  deleting...", flush=True)
            idx.delete(np.concatenate([del_ins, del_base]))
            print("  vacuum...", flush=True)
            idx.vacuum()
            print("  survivor probe...", flush=True)
            assert idx.count == n + total - args.delete_count
            log("delete+vacuum", "count", idx.count)

            # Survivors still found; deleted rows never return.
            survivors = np.setdiff1d(np.arange(total), del_ins - rid_base,
                                     assume_unique=True)
            survivor_ids_global = survivors
            hits, checked = self_recall(
                idx, ins[survivors], ins_buckets[survivors],
                rid_base + survivors,
                sample=args.check_per_step, rng=rng)
            log("delete+vacuum", "survivor_zeroFN_recall",
                hits / checked if checked else 1.0)
            print("  deleted probe...", flush=True)
            miss_del = 0
            for rid in del_ins[:500]:
                i = rid - rid_base
                hh = idx.search(ins[i], k=10,
                                where=[Filter("bucket") == int(ins_buckets[i])],
                                opts=SWEEP_OPTS)
                if rid in [h.row_id for h in hh]:
                    miss_del += 1
            log("delete+vacuum", "deleted_rows_returned", miss_del)
    log("fallback_warnings", "count", w.count)

    # Persistence: reopen and re-probe.
    with SextantIndex.open(tree) as idx:
        assert idx.count == n + total - args.delete_count
        hits, checked = self_recall(idx, ins[survivor_ids_global],
                                    ins_buckets[survivor_ids_global],
                                    rid_base + survivor_ids_global,
                                    sample=300, rng=rng)
        log("reopen", "inserted_zeroFN_recall",
            hits / checked if checked else 1.0)

    ok = (all(v >= 1.0 for g, m, v in RESULTS
              if m.endswith("zeroFN_recall"))
          and RESULTS and w.count == 0)
    print(f"\nVERDICT: {'PASS — zero false negatives, no freshness '
          'fallback' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
