# sextant-python

Python client (ctypes, no compiled module) for the
[Sextant](../sextant-engine) IVF-tree ANN index engine. v1 doctrine:
**build → search → drop** — batch/datalake regime.

## Setup

The engine ships as a prebuilt shared library; point the client at it with
`SEXTANT_LIB`:

```bash
export SEXTANT_LIB=/path/to/sextant-engine/build-capi/libsextant_c.so
pip install .        # runtime dep: numpy only
```

Resolution order: `$SEXTANT_LIB` → `sextant_python/lib/libsextant_c.so`
(bundle it yourself) → `ctypes.util.find_library`. Failure raises
`SextantError` listing every attempt.

## Quickstart

```python
import numpy as np
from sextant_python import SextantIndex, BuildOptions, SearchOptions, Filter

vectors = np.random.rand(100_000, 768).astype(np.float32)

idx = SextantIndex.build(
    vectors,
    filter_cols={
        "lang": ["en", "ja", "xx"] * 33_333 + ["en"],   # String column
        "year": np.arange(100_000, dtype=np.int32),      # Int32 column
        "active": (np.random.rand(100_000) > 0.5).astype(np.uint8),  # Bool
        "tags": [["a", "b"], [], ["c"]] * 33_333 + [[]], # Set column
    },
    payload=[f"doc-{i}".encode() for i in range(100_000)],
    opts=BuildOptions(num_threads=8, leaf_capacity=5000),
)
print(idx.dim, idx.count, idx.metric, idx.columns)

hits = idx.search(vectors[0], k=10)                    # -> list[Hit(row_id, distance)]
hits = idx.search(vectors[:32], k=10)                  # 2-D -> batch, list[list[Hit]]

hits = idx.search(vectors[0], k=10,                    # filtered (conjunction)
                  where=[Filter("lang") == "ja", Filter("year") >= 2020])

idx.search(vectors[0], k=10)                           # locations recorded...
idx.fetch_payload(hits[0].row_id)                      # -> exact bytes
idx.fetch_vector(hits[0].row_id)                       # -> lossy decoded float32[dim]

idx.close()
idx2 = SextantIndex.open(idx.path, leaf_cache_bytes=1 << 30)
```

Distances are squared L2 by default (smaller = better); `metric="ip"` for
inner product. `search`/`fetch_*` are thread-safe on an open handle;
`build`/`rebuild`/`close` are not. `SextantIndex` is a context manager.

**Result contract (all search paths):** the engine guarantees unique
row_ids ordered by distance ascending (row_id descending on exact ties),
at most k per query — sextant-python returns engine output as-is. For
bit-exact top-k parity
with brute force, combine `exhaustive=1, rerank=1, adaptive_w_gap=0,
exact_rerank_base=<corpus>` (the default `adaptive_w_gap=-1` AUTO cut
intentionally widens the returned set).

A filter column declared with `None` data is stored as an empty String
column (engine default fill); numeric predicates via `.in_()`/`.not_in()`
compare through the decimal string form, so pass strings
(`Filter("year").in_(["2020", "2021"])`).

Tiny builds: the engine rejects 0- and 1-row corpora (degenerate PCA)
with a clean `SextantError`.

## The rebuild-only contract (v1 — read this)

**There are no incremental adds and no deletes.** Engine tree inserts are
not exposed in the C API (and not viable on the default quantizer); a
Python-side delta buffer was considered and rejected. To add or remove
data, rebuild from the FULL dataset:

```python
idx.rebuild(full_vectors, filter_cols=..., payload=..., opts=...)
```

`rebuild` streams your data through the engine's push-builder (bounded
RAM; ~30 s for 2.9M × 768 on the reference box), writes a new tree to a
sibling temp path, opens it, then swaps the handle atomically — on failure
the old handle stays open, and the old file is always left on disk
untouched. Real incremental adds land with v3 segmented storage.

## Tuning knobs

| Knob | Where | Notes |
|---|---|---|
| `probe_fraction` | `SearchOptions` | Corpus-fraction probe budget; 0.25/0.5 ≈ 0.96/0.99 recall@10 on dbpedia. Ignored when `n_probe > 0` or `exhaustive`. |
| `n_probe` / `n_probe_ln` | `SearchOptions` | Explicit probe counts (`2**32-1` = all). |
| `rerank` | `SearchOptions` | Rerank top-W by decoded distance; required for the adaptive-W quality contract. |
| `fastscan_W` | `SearchOptions` | Shortlist width (0 = index default). |
| `adaptive_w_gap` | `SearchOptions` | Shortlist cut τ; engine default −1 = AUTO. 0 = off (set this for deterministic k-exact results). |
| `exact_rerank_base` | `SearchOptions` | Pass the float32 corpus to rerank against exact vectors — removes the quantization ranking error entirely. |
| `int8_scan` | `SearchOptions` | −1 = auto; 1 = i8 SDOT kernel (3-4× faster, use only on the rerank-serving path). |
| `threads` / `set_threads()` | index / module | Process-wide scan-pool size (batch sweeps + within-query parallel scan). |
| `leaf_cache_bytes` | `SextantIndex.open` | **Default 0 = plain mmap** (cold-storage doctrine: never silently warm-fabricate). A W-TinyLFU leaf cache pays off only when the hot leaf set fits and repeats. |
| `plane_cache_bytes` | `SextantIndex.open` | Same, for routing planes. |
| `leaf_capacity`, `quantizer`, `pq_m`, `plane_attach`, `stage_budget_mb`, ... | `BuildOptions` | Geometry/quantizer/RAM-budget knobs; all default to engine defaults. |

Recall ceiling honesty: with default 16 B/vector codes, exhaustive decoded
ranking tops out ≈ 0.85 recall@10 on random unit-scale data — that is
quantization, not probe depth. Raise code fidelity or use
`exact_rerank_base` when you need exact-ish ranking.

## Tests

```bash
SEXTANT_LIB=/path/to/libsextant_c.so python -m pytest tests/ -q
```

Skips loudly (session exit) when no engine library is found. Never assert
byte-identical trees: multithreaded builds are nondeterministic by design.
