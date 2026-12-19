# sextant-python

Python client for the [Sextant](../sextant-engine) IVF-tree ANN index
engine. Pure ctypes over `libsextant_c.so` (the engine's stable C ABI,
`include/sextant/sextant_c.h`) — no compiled module, numpy in, numpy out.
Package name `sextant`, import name `sextant_python`, version 0.1.0.

Contract, up front:

- The package is only a binding. Everything below (result ordering,
  mutation rules, recall ceilings) is the engine's behavior, reached
  through the C ABI. Engine reference: the manual in
  `../sextant-engine/docs/manual/` (`03-c-api.md`, `06-mutation.md`).
- Lifecycle: **build → mutate → search**: live insert / delete / vacuum
  (on a handle opened with `writable=True`) between searches, then drop
  when done.
- All failures raise `SextantError` (engine errors, bad arguments,
  library load failures). Nothing raises from the engine as a C++
  exception.
- The on-disk format is not finalized: indexes may need rebuilding
  between pre-1.0 engine releases.

## Install

```sh
pip install ./sextant-python          # runtime dependency: numpy only
```

Requires Python >= 3.10 and an engine build with the C API shared
library:

```sh
meson setup build-capi --native-file clang.ini -Dcapi_shared=true
ninja -C build-capi                    # -> build-capi/libsextant_c.so
```

## Library loading

`import sextant_python` loads the engine library at import time, trying
in order:

1. `$SEXTANT_LIB` — full path to `libsextant_c.so`.
2. `sextant_python/lib/libsextant_c.so` (bundle it yourself).
3. `ctypes.util.find_library("sextant_c")`, then `("sextant")`.

```sh
export SEXTANT_LIB=/path/to/sextant-engine/build-capi/libsextant_c.so
```

Failure raises `SextantError` listing every attempt.

## Tests

```sh
SEXTANT_LIB=/path/to/sextant-engine/build-capi/libsextant_c.so \
    .venv/bin/python -m pytest tests/ -q
```

Without `SEXTANT_LIB`, `tests/conftest.py` falls back to one hard-coded
engine path and otherwise exits the session with return code 4: no
engine, no tests. Builds are single-threaded in the fixtures because
multithreaded builds are nondeterministic in tree bytes — never assert
byte-identical trees.

## Quick start

```python
import numpy as np
from sextant_python import SextantIndex, BuildOptions, SearchOptions, Filter

rng = np.random.default_rng(0)
vecs = rng.standard_normal((5000, 128)).astype(np.float32)

with SextantIndex.build(
    vecs,
    filter_cols={"lang": ["en", "ja", "xx"] * 1666 + ["en", "en"],   # String
                 "year": (np.arange(5000, dtype=np.int32), True),    # Int32, nullable
                 "tags": [["a", "b"], ["c"], []] * 1666 + [[], []]}, # Set
    payload=[f"doc {i}".encode() for i in range(5000)],
    opts=BuildOptions(num_threads=1, leaf_capacity=256),
    path="index.tree",
) as idx:
    print(idx.dim, idx.count, idx.metric, idx.columns)

    hits = idx.search(vecs[0], k=10)                  # -> [Hit(row_id, distance)]
    batch = idx.search(vecs[:8], k=10)                # (m, dim) -> list of lists

    hits = idx.search(vecs[0], k=10,                  # conjunction
                      where=[Filter("lang") == "ja", Filter("year") >= 100])

    blob = idx.fetch_payload(hits[0].row_id)          # -> bytes
    vec = idx.fetch_vector(hits[0].row_id)            # -> float32 (dim,), lossy
```

`SextantIndex` is a context manager; `close()` is idempotent and a
best-effort `__del__` closes the handle.

## Build

```python
idx = SextantIndex.build(vectors, *, filter_cols=None, payload=None,
                         opts=None, path=None)
```

- `vectors`: `(n, dim)` array-like, converted to contiguous float32.
  Streamed through the engine's push-builder in chunks; row ids are
  `0..n-1` in input order. Returns an open index.
- `path`: output file. Default: a fresh temp directory
  (`sextant-*/index.tree`).
- `payload`: one bytes-like per row, optional. Empty payloads are
  allowed.
- `opts`: `BuildOptions` (below). `None` = engine defaults.

`filter_cols` maps a column name to its data, or to a
`(data, nullable)` tuple where `nullable` declares SQL NULL support:

| Input | Column type |
|---|---|
| numpy `int32` / `int64` / `float32` | `int32` / `int64` / `float` |
| numpy `uint8` | `bool` |
| `list` of `str` | `string` |
| `list` of lists / tuples / sets of `str` | `set` |
| `None` | nullable `string`, every row `NULL` |

The kind of a list column is inferred from its first non-`None` row. Other
numpy dtypes raise `SextantError`. Every column must hold exactly `n` rows.
A `None` entry in a `string` or `set` list marks that row `NULL` and
declares the column nullable; combining `nullable=False` with `None` data
or `None` rows raises `SextantError`. Set columns: at most 255 elements per
row, each at most 65535 bytes.

`BuildOptions` — every field `None` = engine default:

| Field | Meaning |
|---|---|
| `quantizer` | `"pq"`, `"local_pq"`, `"scalar_lloydmax"`, `"scalar_uniform"`, `"local_scalar"` |
| `pq_m` | PQ subquantizers (0 = auto dim/4) |
| `k_root`, `leaf_capacity`, `pca_dims`, `max_lloyd_passes` | tree / quantizer geometry (`leaf_capacity` 0 = 5000) |
| `num_threads` | build threads |
| `metric` | `"l2sq"` (default) or `"ip"` |
| `adaptive_probe_gap` | build-time bake (0 = off) |
| `plane_attach`, `plane_rank` | routing plane (default on; rank 0 = 128) |
| `staging_bytes` | push-build RAM budget (0 = 256 MiB) |
| `stage_budget_mb` | cluster staging arena budget (0 = engine default 512) |
| `metrics_path` | JSON-lines build metrics file |
| `cardinality` | comma-separated filter-column cardinality spec (`"name"`, `"name=on|off|auto"`, `"auto"`); unset = all off |

The engine rejects 0- and 1-row corpora (`SextantBuildFinish` →
`SextantError`: empty / degenerate covariance).

## Open

```python
idx = SextantIndex.open(path, *, leaf_cache_bytes=0, plane_cache_bytes=0,
                        writable=False)
```

Read-only handles use direct I/O; the file is never mmapped.
`leaf_cache_bytes > 0` sizes an engine-owned W-TinyLFU leaf cache — pays
off only when the hot leaf set fits. `plane_cache_bytes` is accepted and
ignored. `writable=True` is required for insert / delete / vacuum; the
same calls on a read-only handle raise `SextantError`.

Thread-safety: `search`, `fetch_*` and the scheduler are safe to call
concurrently on an open handle. `build`, `rebuild`, `close` are not.

Properties: `dim`, `count` (logical rows), `uuid` (32 hex chars),
`metric` (`"l2sq"` / `"ip"`), `code_size` (bytes per vector), `path`,
`columns` (`name -> type`), `threads` (scan pool, see below).

## Search

```python
hits = idx.search(query, k=10, *, opts=None, where=None)
```

- 1-D `(dim,)` query → `list[Hit]`; 2-D `(m, dim)` → `list` of per-query
  `list[Hit]` (batch path). A batch shares one predicate list.
- `Hit` is a frozen dataclass `(row_id, distance)`.
- `opts`: a `SearchOptions`; `k` in it is ignored (the `k` argument
  wins).

**Result contract** (all search paths): row ids are unique, ordered by
distance ascending, higher `row_id` first on exact ties, at most `k`
rows. `distance` is squared L2, or the inner-product score with
`metric="ip"`; the engine orders ascending in both cases.

`SearchOptions` — every field `None` = engine default:

| Field | Meaning |
|---|---|
| `probe_fraction` | probe budget as a corpus fraction; the main recall/throughput dial. Ignored when `n_probe > 0` or `exhaustive`. |
| `n_probe`, `n_probe_ln` | explicit probe counts (`2**32 - 1` = all) |
| `fastscan_W` | rerank shortlist width per shard |
| `rerank` | rerank the shortlist by decoded distance; required by the adaptive-W contract |
| `adaptive_w_gap` | shortlist cut; `-1` = AUTO (engine default), `0` = off |
| `adaptive_probe_gap`, `plane_pre_prune` | probe pruning dials (`plane_pre_prune` 0 = engine default 0.25, `< 0` = off) |
| `exhaustive` | probe all leaves, gap pruning off |
| `int8_scan` | `-1` auto (int8 on AVX512/VNNI, float otherwise), `0`/`1` force |
| `search_threads` | threads for one batch sweep |
| `exact_rerank_base` | `(n, dim)` float32 corpus, row-indexed by `row_id`, for exact rerank |

Recall caveats:

- Stored codes are the only copy of a vector and they are lossy.
  Ranking by decoded distance has a ceiling that no probe depth lifts:
  the test suite measures roughly 0.85 recall@10 on random 32-dim data
  with default 16-byte codes, even exhaustive. For the engine's own
  figure, strict decoded top-10 recall on cohere10m is 0.9477.
- To rank exactly, pass the originals:
  `SearchOptions(exhaustive=1, rerank=1, exact_rerank_base=corpus)`.
  With `adaptive_w_gap=0` too, results match brute-force squared L2
  row for row. The array is pinned for the duration of the call (or the
  scheduler's lifetime).
- With the default `adaptive_w_gap=-1`, the engine may consider more
  than `k` candidates internally; the Python side allocates `k` slots,
  so you still get at most `k` rows, but the set is not guaranteed
  k-exact.
- `int8_scan=1` is faster but not score-bit-identical: raw-ranking
  recall drops (dbpedia 100K flat: -25pp; tau-rerank path: ~0). Use it
  on the rerank-serving path only.
- `exhaustive` with `k` larger than the corpus is still shortlist-capped:
  expect fewer rows than `count`.
- A NaN query does not crash; the result is unspecified.

### Filters

`Filter(name)` names a filter column; operators derive a predicate.
Pass a list to `where=` — predicates are ANDed.

```python
Filter("lang") == "ja"                       # EQ (str; numeric via int/float)
Filter("lang") != "ja"                       # NEQ
Filter("active") == True                     # Bool column (stored as 1/0)
Filter("year") < 2000                        # LT; also <=, >, >= (numeric)
Filter("year").between(1990, 1999)           # inclusive range
Filter("lang").prefix("ja")                  # string prefix
Filter("lang").in_(["en", "ja"])             # membership
Filter("lang").not_in(["xx"])
Filter("tags").contains("a")                 # set column
Filter("tags").contains_any(["a", "b"])
Filter("tags").contains_all(["a", "b"])
Filter("lat").geo_radius("lng", 35.6, 139.7, 50.0)         # haversine, km
Filter("lat").geo_box("lng", 35.0, 139.0, 36.0, 140.0)
Filter("year").is_null()                     # also .is_not_null()
```

Rules the engine enforces:

- The operator must apply to the column type (`PREFIX` on an `int32`
  column is an error). Geo predicates name the latitude column in
  `Filter(...)` and the longitude column by name; both must be numeric.
- `in_` / `not_in` take `str` or `bytes` only. On numeric columns the
  engine compares the decimal string form, so write
  `Filter("year").in_(["2020", "2021"])`.
- List predicates must be non-empty; a bare `Filter("year")` without an
  operator raises `SextantError`.
- Numeric predicate values are doubles, narrowed to binary32 at
  evaluation on `float` columns.
- `IS NULL` matches only rows flagged NULL in a column declared
  nullable (see Build and Mutation).

## Fetch by row_id

```python
blob = idx.fetch_payload(42)     # -> bytes; b"" when the row has no payload
vec = idx.fetch_vector(42)       # -> np.float32 (dim,)
```

Both are addressed by `row_id` and work on a freshly opened index with
no prior search — there is no search-side location state. Both raise
`SextantError` for an unknown or deleted row. On a live row with an
empty payload (or on a payload-less index), `fetch_payload` returns `b""`.

`fetch_vector` decodes the stored codes: expect roughly `1e-2` relative
error per the engine header, and worse on some coordinates. The tests
only gate max abs error < 0.6 and correlation > 0.9 on a 16-dim
fixture. Do not use it to recover originals.

## Mutation

Open writable, then insert / delete / vacuum. The engine's single-writer
contract:

- One writable handle per index; one mutation at a time.
- Never run a search on a handle while a mutation is in flight on it.
  Each mutation call here is synchronous: let it return before the next
  search or mutation on that handle. Readers use separate read-only
  handles.
- `insert` carries no payloads, and indexes built **with** payloads
  reject inserts (`insert_batch does not support payload-bearing
  indexes yet`).

```python
# Payload-less index WITHOUT filter columns, "p.tree", and one WITH,
# "f.tree" (lang nullable, year int32 nullable):
with SextantIndex.open("p.tree", writable=True) as rw:
    rw.insert(new_vecs)                               # (n, dim) or (dim,)

with SextantIndex.open("f.tree", writable=True) as rw:
    # Every declared column is required, n rows each.
    rw.insert(new_vecs,
              filter_cols={"lang": ["ja", None],                      # None = NULL
                           "year": np.array([2024, 0], np.int32)},
              filter_nulls={"year": np.array([0, 1], np.uint8)})      # 1 = NULL
    rw.delete([7, 9, 1000000])                        # not-found ids skipped
    rw.vacuum()                                       # repair filter summaries
```

- `insert(vectors, *, filter_cols=None, filter_nulls=None)`: row ids
  continue from the current count. Leaves over 2×`leaf_capacity` split.
  `filter_cols` uses the same shapes as `build` (without the
  `(data, nullable)` tuple) and must name exactly as many columns as the
  index declares; a filterless index rejects it, a filtered index
  requires it. Values may lie outside the build-time ranges: per-leaf
  filter summaries are recomputed exactly at insert. `filter_nulls`
  maps a column name to a `uint8` mask (1 = NULL); it works for
  numeric, String and Set columns. In String/Set lists a `None` row
  also marks NULL; a `None` inside a Set row raises `SextantError`. NULLs
  on a non-nullable column are ignored.
- `delete(row_ids)`: compacts codes eagerly; **filter summaries are
  stale until `vacuum()`** — filtered searches may miss or over-include
  in the meantime. Vector search sees the deletion immediately.
- `vacuum()`: repairs filter summaries only. It never refits quantizer
  state.

At **build** time, `None` column data and `None` entries in String/Set
lists are written as NULL (and declare the column nullable). `build` has
no `filter_nulls` argument, so NULL rows on fixed-width numeric/bool
columns arise only from `insert`.

### When to rebuild instead

Mutation is for appending and removing rows on a stable corpus. Rebuild
from the full dataset when you need any of:

- new rows to carry payloads, or a changed filter-column schema;
- refitted per-leaf rulers, a refitted routing plane, or sequential
  row ids — per-leaf rulers are frozen through generations and
  `vacuum()` never refits anything; a fresh build is the only path that
  does;
- a response to distribution drift (the engine's `drift-check` CLI is
  the signal).

```python
idx.rebuild(full_vectors, *, filter_cols=None, payload=None, opts=None)
```

`rebuild` streams the full dataset through the push-builder into a new
tree beside the old one, opens it, then swaps the handle. On failure
the old handle stays open; the old file is left on disk untouched.
Afterwards `idx.path` points at the new tree. It stops any live
scheduler on the index first. Two rules to plan for:

- The new handle keeps the open mode: a `writable=True` handle stays
  writable after `rebuild`.
- Omitting `filter_cols` (`None`) on a filtered index or `payload`
  (`None`) on a payload-bearing index raises `SextantError` (the old
  handle stays open). Pass `filter_cols={}` to explicitly drop filter
  columns.

## Request scheduler

`SextantIndex.scheduler(...)` batches single-query arrivals into
`search_batch` windows, giving a concurrent request stream batch
throughput. It starts its sweeper thread immediately.

```python
from sextant_python import SearchOptions

with idx.scheduler(
    opts=SearchOptions(n_probe=64, rerank=1),   # base opts; must not set k
    window_max_us=100_000,                      # 0 = 100 ms
    idle_close_us=200,                          # 0 = 200 us
    max_window_queries=4096,                    # 0 = 4096
    result_cache_entries=0,                     # 0 = off
    search_threads=1,                           # 0 = 1
    max_inflight_windows=2,                     # 0 = engine default 2
) as sched:
    hits = sched.submit(q, k=10, where=[Filter("lang") == "ja"],
                        max_delay_us=0, probe_fraction=0.0)
    out = sched.submit(Q, k=10)                 # (m, dim) -> list of lists
    snap = sched.stats()                        # SchedulerStats delta
sched.stop()                                    # idempotent
```

- `submit(query, k=10, *, where=None, max_delay_us=0, probe_fraction=0.0)`
  is thread-safe and blocks until the query's window has been swept.
  `max_delay_us` is the queueing delay the request accepts (0 = the
  scheduler's `window_max_us`); `probe_fraction` (0 = base) is the
  per-request probe depth. A 2-D query is submitted row by row —
  coalescing comes from concurrent callers.
- Result cache: with `result_cache_entries > 0`, exact repeats are
  served from the cache (`cache_hits` in stats). A different `k` is a
  different cache key.
- `stats()` returns a delta snapshot — `windows`, `queries` (including
  cache hits), `cache_hits`, `sweep_ns`, `peak_inflight`,
  `delay_p50_ns`, `delay_p99_ns` — and **resets the counters on every
  read**. Delay percentiles are 0 when nothing was dispatched.
- `stop()` drains the queue and **frees** the scheduler; later
  `submit` / `stats` raise `SextantError` without blocking.
- The index must outlive the scheduler: `close()` and `rebuild()` stop
  live schedulers on the index first.
- `opts.exact_rerank_base` memory stays pinned for the scheduler's
  lifetime.
- Parity with `search`: the tests pin `n_probe`, `rerank=1`,
  `adaptive_w_gap=0`, `int8_scan=0` to get row-for-row agreement. Do
  not expect bit-identical distances under default adaptive-W options.

## Scan pool

The engine's scan pool is process-wide (shared by within-query parallel
scanning, batch sweeps and scheduler windows):

```python
from sextant_python import set_threads, get_threads

set_threads(8)      # returns the new count; 0 = hardware_concurrency
get_threads()       # -> int
idx.threads         # same pool, as a property (get and set)
```

## Known limits and gotchas

- Decoded-distance recall ceiling: see Search. Raise probe depth and
  you hit it; use `exact_rerank_base` for exact ranking.
- `fetch_vector` is lossy (see Fetch). Never round-trip vectors through
  the index.
- 0- and 1-row builds are rejected (degenerate PCA) with a clean
  `SextantError`.
- Numeric `in_` / `not_in` compare via decimal strings.
- Mutation: single-writer, no payloads on insert, payload-bearing
  indexes reject insert, deletes leave filter summaries stale until
  `vacuum()`.
- Build-time `None` column data produces an all-NULL nullable `string`
  column (and `None` rows in `string`/`set` lists are NULL); fixed-width
  numeric/bool columns take NULLs only via `insert(filter_nulls=...)`.
- The legacy leaf-pointer fetch (`sextant_search2` locations +
  `sextant_fetch_payload` / `sextant_fetch_vector`) is deliberately not
  bound — the engine reports those locations as always NULL. Fetch is
  row-addressed.
- `leaf_cache_bytes=0` is zero-DRAM direct I/O, not an mmap.
- On-disk format v2 only; pre-1.0 engine releases may require a
  rebuild.

## API reference

Everything is importable from `sextant_python`. `__version__` is
`"0.1.0"`.

```python
# Exceptions
SextantError(Exception)

# Hit — frozen dataclass
Hit(row_id: int, distance: float)

# BuildOptions — dataclass, all fields default None (= engine default)
BuildOptions(quantizer=None, pq_m=None, k_root=None, leaf_capacity=None,
             pca_dims=None, num_threads=None, max_lloyd_passes=None,
             metric=None, adaptive_probe_gap=None, plane_attach=None,
             plane_rank=None, staging_bytes=None, metrics_path=None,
             cardinality=None, stage_budget_mb=None)

# SearchOptions — dataclass, all fields default None (= engine default)
SearchOptions(k=None, n_probe=None, n_probe_ln=None, fastscan_W=None,
              adaptive_probe_gap=None, rerank=None, adaptive_w_gap=None,
              search_threads=None, int8_scan=None, exhaustive=None,
              probe_fraction=None, plane_pre_prune=None,
              exact_rerank_base=None)

# SextantIndex
SextantIndex.build(vectors, *, filter_cols=None, payload=None, opts=None,
                   path=None) -> SextantIndex
SextantIndex.open(path, *, leaf_cache_bytes=0, plane_cache_bytes=0,
                  writable=False) -> SextantIndex
SextantIndex.search(query, k=10, *, opts=None, where=None) -> list[Hit] | list[list[Hit]]
SextantIndex.fetch_payload(row_id) -> bytes
SextantIndex.fetch_vector(row_id) -> np.ndarray            # float32 (dim,)
SextantIndex.insert(vectors, *, filter_cols=None, filter_nulls=None) -> None
SextantIndex.delete(row_ids) -> None
SextantIndex.vacuum() -> None
SextantIndex.rebuild(vectors, *, filter_cols=None, payload=None, opts=None) -> None
SextantIndex.scheduler(*, opts=None, window_max_us=0, idle_close_us=0,
                       max_window_queries=0, result_cache_entries=0,
                       search_threads=0, max_inflight_windows=0) -> Scheduler
SextantIndex.close() -> None
# properties: dim, count, uuid, metric, code_size, path, columns, threads
# context manager; close() idempotent

# Filter
Filter(column: str)
Filter.__eq__ / __ne__(str | bytes | bool | int | float)
Filter.__lt__ / __le__ / __gt__ / __ge__(int | float)
Filter.between(lo, hi)
Filter.prefix(s)
Filter.in_(values)            # values: str | bytes
Filter.not_in(values)
Filter.contains(s)
Filter.contains_any(values)
Filter.contains_all(values)
Filter.geo_radius(lng_col, lat, lng, radius_km)
Filter.geo_box(lng_col, min_lat, min_lng, max_lat, max_lng)
Filter.is_null()
Filter.is_not_null()

# Scheduler — also a context manager
Scheduler.submit(query, k=10, *, where=None, max_delay_us=0,
                 probe_fraction=0.0) -> list[Hit] | list[list[Hit]]
Scheduler.stats() -> SchedulerStats
Scheduler.stop() -> None

# SchedulerStats — frozen dataclass (delta; counters reset on each read)
SchedulerStats(windows, queries, cache_hits, sweep_ns, peak_inflight,
               delay_p50_ns, delay_p99_ns)

# Scan pool (module level)
set_threads(n) -> int
get_threads() -> int
```

`__all__`: `SextantIndex`, `Hit`, `BuildOptions`, `SearchOptions`,
`Filter`, `SextantError`, `set_threads`, `get_threads`, `Scheduler`,
`SchedulerStats`.
