#!/usr/bin/env python
"""Deferred gate-2 timing/QPS cells (docs/mutation-gates-results.md
'Deferred cells'): on a copy of T2 (1.25M x 768, CulturX mixed):

  a. cold QPS static vs after +50k inserts (v2 per-leaf plane layout)
  b. insert throughput across 5 x 10k steps (O(rows) or worse?)
  c. delete-10k and vacuum throughput

Single-query search loop (test_batch_parity is broken upstream), 1
thread, cold caches via `sudo sh -c 'zpool sync pastry; sync; echo 3 >
/proc/sys/vm/drop_caches'` before each cold QPS cell.

Usage: SEXTANT_LIB=<engine>/build-capi/libsextant_c.so \
  .venv/bin/python scripts/mutation_timing.py
"""
from __future__ import annotations

import os
import resource
import shutil
import subprocess
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sextant_python import SextantIndex, SearchOptions  # noqa: E402

DATA = "/mnt/sextant/culturax1m/mixed"
WORK = "/mnt/sextant/culturax1m/mutation-timing"
TREE = os.path.join(WORK, "T2t.tree")
POOL = "pastry"
NQ = 1000
OPTS = SearchOptions(k=10, probe_fraction=0.1, plane_pre_prune=0.25, rerank=1)


def read_fbin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        a = np.fromfile(f, dtype=np.float32, count=n * d)
    return a.reshape(n, d)


def cold():
    subprocess.run(["sudo", "sh", "-c",
                    f"zpool sync {POOL} && sync && "
                    "echo 3 > /proc/sys/vm/drop_caches"], check=True)
    time.sleep(1)


def qps_cold(tag):
    """Cold single-query QPS over a FRESH read-only handle."""
    q = read_fbin(os.path.join(DATA, "en_q.fbin"))[:NQ]
    cold()
    idx = SextantIndex.open(TREE)
    t0 = time.perf_counter()
    for qi in range(q.shape[0]):
        idx.search(q[qi], k=10, opts=OPTS)
    dt = time.perf_counter() - t0
    idx.close()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[timing] {tag}: nq={q.shape[0]} wall={dt:.2f}s "
          f"QPS={q.shape[0] / dt:.1f} rss_max={rss:.0f}MiB", flush=True)


def main():
    os.makedirs(WORK, exist_ok=True)
    if not os.path.exists(TREE):
        shutil.copy2(os.path.join(DATA, "T2.tree"), TREE)

    it = read_fbin(os.path.join(DATA, "it.fbin"))  # 50k x 768
    idx = SextantIndex.open(TREE, writable=True)
    base_n = idx.count
    print(f"[timing] base_rows={base_n} tree={TREE}", flush=True)

    # (a-static) cold QPS on the untouched copy.
    idx.close()
    qps_cold("static_cold")

    # (b) insert 5 x 10k with per-step timing.
    idx = SextantIndex.open(TREE, writable=True)
    STEP = 10_000
    for s in range(1, 6):
        t0 = time.perf_counter()
        idx.insert(it[(s - 1) * STEP: s * STEP])
        dt = time.perf_counter() - t0
        print(f"[timing] insert_step={s} rows={STEP} wall={dt:.2f}s "
              f"rows_per_s={STEP / dt:.0f} total={s * STEP}", flush=True)

    # (a-mutated) cold QPS after +50k inserts (v2 layout).
    idx.close()
    qps_cold("after50k_cold")

    # (c) delete 10k base rows, then vacuum.
    idx = SextantIndex.open(TREE, writable=True)
    rng = np.random.default_rng(7)
    doomed = rng.choice(base_n, size=STEP, replace=False)
    t0 = time.perf_counter()
    idx.delete(doomed)
    dt = time.perf_counter() - t0
    print(f"[timing] delete rows={STEP} wall={dt:.2f}s "
          f"rows_per_s={STEP / dt:.0f}", flush=True)
    t0 = time.perf_counter()
    idx.vacuum()
    dt = time.perf_counter() - t0
    print(f"[timing] vacuum wall={dt:.2f}s rows_per_s={base_n / dt:.0f}",
          flush=True)
    idx.close()


if __name__ == "__main__":
    main()
