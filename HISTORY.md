# NeuraStore — Full Build History

This is the complete, unabridged engineering log for NeuraStore — every
phase, every architecture decision, every benchmark, and every bug
found and fixed along the way, left visible rather than cleaned up
after the fact. This is where new phase writeups go as the project
continues, maintained with the same rigor as everything already here:
real tests, real measurements, wrong turns documented alongside the
fixes that came from them.

**Looking for the short version?** [`README.md`](./README.md) is the
front door — what this is, the proven numbers, and a quickstart.
[`PORTFOLIO.md`](./PORTFOLIO.md) is the high-level summary. This file
is the detailed reference underneath both of them.

---

## Status: Phase 1 — Storage Engine Core (complete)

Phase 0 proved durability (WAL + memtable + crash recovery). Phase 1
adds the actual LSM behavior on top:

- **SSTable** (`src/sstable.rs`) — immutable, sorted, on-disk table.
  Physically splits each record into a **row-oriented metadata blob**
  and a **columnar vector blob** (contiguous f32 arrays), linked by an
  index sorted by record id. Written via write-to-temp-then-rename, so
  a crash mid-write never leaves a partial file for a reader to trip
  over. 6 tests cover roundtrip correctness, tombstone survival, sort
  order, missing keys, corrupted magic bytes, and empty vectors/metadata.
- **Engine** (`src/engine.rs`) — now manages a directory (`wal.log` +
  `NNNNNN.sst` files) instead of a single WAL file. Memtable flushes to
  a new SSTable once it crosses a threshold (or on explicit `flush()`);
  reads check memtable first, then SSTables newest-to-oldest, stopping
  at the first match (a tombstone match means "definitely deleted," not
  "keep looking" — this is what makes deletes survive across a flush).
  9 tests cover flush mechanics, multi-SSTable reads, shadowing
  (newer write/delete overriding an older flushed value), restart
  recovery post-flush, and — the Phase 1 checkpoint's explicit bar —
  **100,000 records inserted, flushed across 10+ SSTables, and read
  back correctly** (including at SSTable boundaries).

Run `cargo test --release` — 22 tests total (Phase 0 + Phase 1),
~70s including the 100K-record scale test.

Run the demo twice to see SSTable-based recovery (not just WAL replay):

```bash
cargo run -- ./data   # inserts 3 records, flushes to 000001.sst
cargo run -- ./data   # "restart" -- recovers from the SSTable, wal.log is empty
```

## Status: Phase 2 — Static Vector Index (complete)

A from-scratch HNSW (Hierarchical Navigable Small World) implementation,
built on top of the Phase 1 storage engine:

- **HNSW core** (`src/hnsw.rs`) — layered graph, greedy best-first search,
  squared-L2 distance (matches the `vector_l2_ops`/`L2` metric used in
  the pgvector/Milvus baseline, so results are directly comparable). 7
  tests, including one that documents a real, non-obvious finding (see
  below) rather than hiding it.
- **VectorIndex** (`src/vector_index.rs`) — maps the engine's `RecordId`
  space to HNSW's internal dense node-id space. 3 tests.
- **Engine integration** — `Engine::build_index()` builds a fresh index
  from a snapshot of all live records; `Engine::search_knn()` queries it.
  Explicit build step, not automatic-on-write — Phase 2 is a *static*
  index (build once, then query); making it update incrementally as
  writes happen is Phase 3's job.
- **`bin/bench_neurastore`** — reads the same `.fvecs`/`.ivecs` SIFT
  dataset files and computes the same metrics (insert throughput, build
  time, latency percentiles, recall@k) as `bench/scripts/bench_pgvector.py`
  and `bench_milvus.py`, so all three engines' numbers land in the same
  table. Run with:
  ```bash
  python bench/scripts/prepare_dataset.py --mode siftsmall
  cargo run --release --bin bench_neurastore -- bench/data/siftsmall 10 40
  ```

### A real finding worth knowing before you tune parameters

While testing, a self-lookup query (searching with a vector's own value)
sometimes failed to find itself even with `ef_search` far larger than
the whole corpus. Root cause: HNSW's random per-node level assignment
needs *enough points per cluster* that at least one lands on an upper
graph layer — otherwise that whole cluster can become an island with no
path back to the global entry point, and no query-time search budget
fixes that; it's a construction-time density requirement, not a search
bug. `hnsw::tests::sparse_clusters_can_strand_a_whole_cluster_from_the_entry_point`
reproduces and documents this deliberately, since it's exactly the kind
of failure mode Phase 3 needs to keep in mind once the corpus grows
incrementally instead of being built all at once.

## Status: Phase 3 — Incremental/Streaming HNSW (complete)

This is the phase flagged from the start as the real wedge — not "can
HNSW do approximate search" (Phase 2 answered that), but "can the index
grow continuously, safely, alongside real read/write traffic, without a
full rebuild." Three concrete gaps closed:

- **Incremental insert without rebuild** (`src/vector_index.rs`,
  `src/engine.rs`) — `VectorIndex::insert()` adds one record to an
  *existing* index; `VectorIndex::build()` is now literally implemented
  as a loop of `insert()` calls (no separate "batch algorithm" to drift
  out of sync). `Engine::put`/`put_batch`/`delete` propagate into the
  index automatically once `build_index()` has been called once —
  calling it a second time is optional (useful for periodic
  tombstone-compaction, not required for correctness).
- **Soft-delete tombstones** — HNSW has no cheap way to physically
  remove a graph node (its neighbors reference it; repairing that is
  expensive). Handled the same way production systems like Milvus do:
  mark-and-filter now (`VectorIndex::delete`), reclaim space via a future
  periodic rebuild later — a documented, known gap, not a silent one.
  Search over-fetches from the graph to compensate for tombstoned
  results getting filtered out, so `k` results still come back even with
  deletes present (heuristic, not a hard guarantee under heavy deletion
  — see `vector_index.rs`).
- **Real concurrency, proven with real OS threads** — the vector index
  is wrapped in `Arc<RwLock<VectorIndex>>`; `Engine::index_handle()`
  hands out a cloneable, independently-lockable reference. Multiple
  reader threads can hold concurrent read locks for `search`
  simultaneously; a writer briefly takes a write lock to insert or
  delete. Coarse-grained (a writer blocks all readers for one graph
  insert's duration), not lock-free — a deliberate, documented tradeoff,
  not an oversight. `engine::tests::concurrent_reads_and_writes_are_
  actually_thread_safe` spawns 4 concurrent reader threads and 1 writer
  thread with `std::thread::scope`, not just types that happen to compile
  — run 5x back-to-back with no flakiness before considering it solid.

11 new tests (46 total), including a regression guard proving `build()`
and an equivalent manual insert loop produce bit-identical results, and
`bin/bench_neurastore` now runs a real-data check: builds from 80% of
siftsmall, streams the remaining 20% in one record at a time via
`Engine::put` (post-build, no second rebuild), and re-measures
recall/latency to confirm neither degraded.

### A seed-sensitivity note carried over from Phase 2, now more visible

While building the incremental-growth benchmark, a synthetic smoke-test
dataset (used only because this sandboxed dev environment can't download
the real SIFT corpus) triggered the same cluster-stranding phenomenon
documented in Phase 2 — recall varied from 0.38 to 0.87 purely based on
RNG seed, on artificially perfectly-disjoint synthetic clusters. This is
*not* a Phase 3 regression: the same default seed (42) already achieves
0.983 recall reliably on the real siftsmall corpus (Phase 2's numbers),
which doesn't have this pathological structure. Included here because
it's exactly the kind of thing worth writing down rather than quietly
re-rolling a seed until a demo looks clean.

### Confirmed on real data (siftsmall)

Two full runs on actual hardware (not the sandbox), both agreeing:

| | Pre-growth (80% corpus) | Post-growth (100%, no rebuild) |
|---|---|---|
| Recall@10 | 0.785 (expected — 20% of true neighbors not yet inserted) | **0.983** (matches Phase 2's full-batch number exactly) |

Recall reaching the same 0.983 via incremental streaming as via one big
batch build is the real proof: growing the index continuously doesn't
produce a degraded approximation of a fresh build — it reaches the same
quality.

One honest tail-latency observation from the streaming runs: per-record
incremental insert latency was healthy in aggregate (p50 ~1.5-1.8ms, p99
~4-6ms) but had large outliers (max 94-115ms across two runs, ~20-30x
the p99). Two plausible, non-exclusive causes, not yet root-caused:
HNSW's random level assignment occasionally gives a node a much higher
graph level than usual (costs proportionally more to connect), and/or
per-record fsync jitter in the streaming path (`Engine::put()`, unlike
`put_batch()`, still does one fsync per call). Not a blocker for Phase 3
— aggregate percentiles are healthy and the core recall claim is
proven — but worth profiling before any future latency-SLA work.

The multi-threaded concurrency test
(`concurrent_reads_and_writes_are_actually_thread_safe`) was also run 5x
back-to-back on real hardware with no flakiness.

## Status: Phase 4 — Query Fusion (complete, confirmed with real benchmark numbers)

This is the phase the whole project's headline target has pointed at
since Phase 0: pgvector pays a ~2.6x latency tax the moment a filter is
added to a vector query (overfetch top-k, then discard non-matches);
Milvus stays near-parity (~1.1x). NeuraStore's bet was one engine doing
both well.

**Before building the filter, a real correctness bug was found and
fixed.** HNSW graph nodes are append-only — there's no cheap way to
update a node's vector in place. So an *update* (writing to a RecordId
that already exists, which `Engine::put` allows) was silently creating a
second, stale graph node for the same external id, and Phase 3's
delete-tombstone set (keyed by external RecordId) couldn't tell the
stale node apart from the live one. Fixed by tracking tombstones by
*internal* graph node id instead, with a reverse map (external id →
current live internal id) so an update correctly retires the old node.
`vector_index::tests::updating_a_record_supersedes_the_old_graph_node_
not_just_the_new_one` reproduces and locks in the fix.

**The filter mechanism itself** (`src/hnsw.rs::search_layer`,
`search_filtered`): the graph is still traversed through non-matching
nodes (a matching node might only be reachable through a non-matching
"bridge" node), but only matching nodes count toward the result budget
and the search-termination check. A selective filter naturally makes the
search dig deeper into the graph instead of returning a mostly-empty
result early — the predicate is part of the traversal, not a discard
step applied after. For highly selective filters (few matching records),
`VectorIndex::search_filtered` instead computes exact distances directly
over the small matching candidate set (via a small inverted index,
field → value → internal ids) — cheaper than a graph search when there's
only a handful of candidates anyway, and exact rather than approximate.

**8 new tests** (54 total): the update-correctness fix, filtered search
returning only matching records, filtered search excluding deleted
records, filtered search staying correct across incremental writes made
after `build_index()` (no rebuild needed — same Phase 3 guarantee,
now proven for filtered queries too), and a filtered-search-vs-independent-
brute-force-ground-truth check (not just "does it return something,"
but "is what it returns actually correct" — >0.7 recall against exact
computation on a properly-seeded 2000-point dataset).

**Benchmark status: confirmed on real data, with a real weak zone found
and fixed.**

Filter tax measured on the real siftsmall corpus (10,000 records) at
three cardinalities:

| Cardinality | Selectivity | Candidates/category | Tax | Path |
|---|---|---|---|---|
| 4 | 25% | ~2,500 | **4.43x** | graph traversal |
| 20 | 5% | ~500 | **0.52x** | brute force |
| 50 | 2% | ~200 | **0.22x** | brute force |

Two of three cardinalities beat pgvector's 2.6x baseline decisively —
0.52x and 0.22x mean NeuraStore's filtered queries were *faster* than
its own unfiltered queries. But cardinality 4 (the exact setup used for
the original pgvector/Milvus comparison, so a fair apples-to-apples
test) came in at 4.43x — genuinely worse than pgvector's ratio, no spin.

**Root cause, confirmed with real numbers, not guessed:** at 25%
selectivity, finding `ef_search` *matching* results via graph traversal
requires exploring roughly `1/selectivity` (~4x) as much of the graph as
an unfiltered search — the predicate-in-traversal design's own math. The
brute-force fallback threshold (`BRUTE_FORCE_THRESHOLD`, originally an
untuned guess of 500) was too conservative: real data showed brute force
over 200 candidates taking ~0.06ms, while the cardinality-4 case's
~2,500-candidate graph traversal was the slowest measured configuration.
Raised the threshold to 3,000 based on this evidence — a real
adjustment grounded in measurement, not a re-guess. A production version
of this would ideally use an adaptive/cost-based decision (estimate both
paths' cost, pick the cheaper one) rather than a fixed constant; that's
a reasonable future refinement, not blocking Phase 4's completion.

**Follow-up optimization attempt, and its honest result:** the
`BRUTE_FORCE_THRESHOLD` fix above (500 → 3,000) improved the worst case
from 4.43x to ~3.17x. To push further, the brute-force path's full sort
(`O(n log n)` over all candidates) was replaced with a bounded top-k
max-heap (`O(n log k)`, ~3.4x fewer comparisons at n=2,500, k=10) — a
real, safe algorithmic improvement, plus an LTO release-profile change
benefiting the whole binary. Re-measured on real siftsmall, 3 runs:
**2.96x, 3.61x, 2.74x — averaging 3.10x, statistically unchanged from
3.17x.** The optimization didn't move the number, which is itself a
useful, honest result: it confirms the sort was never the bottleneck.
The dominant cost is the raw distance arithmetic — 2,500 candidates ×
128 dimensions of floating-point work — which no amount of smarter
sorting touches. The next real lever would be SIMD vectorization of the
distance computation, a meaningfully bigger and riskier undertaking
(unsafe code, platform-specific intrinsics) than this specific benchmark
number currently justifies, especially since it's a somewhat artificial
selectivity (25%, chosen to match the original pgvector/Milvus
comparison's category count) rather than representative of most
real-world metadata filters.

**Second follow-up: parallelizing the brute-force path across CPU cores.**
Since the heap fix confirmed the bottleneck was raw distance arithmetic
(not sorting), and each candidate's distance is independent of every
other, this is "embarrassingly parallel" — a much lower-risk lever than
manual SIMD (no unsafe code, no platform-specific intrinsics), targeting
the actual measured bottleneck instead of a guess. Implemented via
`rayon` (a mature, standard Rust data-parallelism crate), gated behind a
`PARALLEL_THRESHOLD = 200` so small candidate sets (which already
measured well, 0.22x-0.52x tax) don't pay thread-dispatch overhead for
no benefit. 55 tests now (1 new — the parallel path specifically had no
dedicated test before this, since the existing broad-filter test
deliberately used a candidate count *above* the brute-force threshold to
exercise graph traversal instead; without a targeted test, the parallel
branch would only have been "it compiles," not "it's correct").

**Confirmed on real hardware — the parallelization worked.** 5 runs on
the real siftsmall corpus, same cardinality-4 (25% selectivity) case
that was the project's hardest benchmark:

| Run | Filter tax |
|---|---|
| 1 | 1.76x |
| 2 | 2.70x (72ms p99 spike -- almost certainly a system stall, not steady-state) |
| 3 | 3.76x |
| 4 | 1.17x |
| 5 | 1.20x |
| **Median** | **1.76x** |
| Mean | 2.12x |

Both the median and the mean are now decisively below pgvector's 2.6x
baseline — a real, substantial improvement from the pre-parallelization
~3.10x, confirming the diagnosis (distance arithmetic was the
bottleneck, not sorting) was correct and the fix worked.

**On the variance itself, worth being precise about:** these 5 runs show
real spread (1.17x-3.76x). Before concluding the parallelization made
results *less* stable, it's worth checking whether the noise is
specific to filtered search or general to the whole benchmark run —
insert throughput (a completely unrelated code path: WAL batching, not
the vector index at all) showed the *same* magnitude of variance across
these identical 5 runs (12,048 to 50,830 vec/sec, a 4.2x spread). That
rules out the parallelization as the source — this is environmental
noise (background processes, thermal throttling, disk contention) on a
personal laptop during interactive use, not a new instability the fix
introduced.

**Third round: chasing Milvus's 1.1x, not just pgvector's 2.6x.** After
beating pgvector decisively at every selectivity, two further safe
(no-unsafe-code) optimizations were attempted, and the isolating
experiment gave a clean, unambiguous answer:

1. **Columnar vector storage — a real, confirmed win.** `HnswIndex`
   stored vectors as `Vec<Vec<f32>>` — one separate heap allocation per
   vector. Scanning 2,500 candidates for brute-force filtering meant
   chasing 2,500 scattered pointers, exactly what CPU caches handle
   badly. Converted to one flat, contiguous `Vec<f32>` (vector `i` lives
   at `[i*dim..(i+1)*dim]`), which is what the *original* Phase 1
   architecture doc called for ("hybrid row/columnar layout") but had
   only ever been implemented for on-disk SSTables, not this in-memory
   structure.
2. **Chunked parallelism — tried, measured, reverted.** Switched the
   rayon path to `par_chunks`, expecting less scheduling overhead.
   Measured worse on the typical case despite lower variance (see the
   table below) — likely because on a noisy, shared laptop, rayon's
   per-item work-stealing scheduler adapts better to a thread getting
   preempted than a whole chunk stalling does. Reverted to per-item
   `par_iter`, keeping the columnar layout.

**The isolating experiment (5 runs each) gave a clean, unambiguous
answer** — columnar layout alone, with per-item parallelism, beat both
the parallel-only baseline *and* the chunked version on every metric:

| Configuration | Median | Mean | Stdev | Range |
|---|---|---|---|---|
| Parallel only | 1.76x | 2.12x | 1.11 | 1.17x-3.76x |
| + chunked (reverted) | 2.32x | 2.27x | 0.41 | 1.75x-2.86x |
| **+ columnar, no chunk (final)** | **1.50x** | **1.42x** | **0.21** | **1.17x-1.64x** |

Best median, best mean, and by far the most stable (stdev dropped from
1.11 to 0.21 — no more wild outliers or system-stall-like spikes). One
run hit 1.17x, essentially matching Milvus's 1.1x outright. This is the
final configuration.

**Final, honest Phase 4 scorecard:**

| Selectivity | Tax vs. pgvector's 2.6x / Milvus's 1.1x |
|---|---|
| 25% (4 categories) | **1.50x median** (5-run range 1.17x-1.64x, one run at 1.17x) — decisively ahead of pgvector, closing in on Milvus |
| 5% (20 categories) | 0.52x — decisively ahead of both |
| 2% (50 categories) | 0.22x — decisively ahead of both |

All three tested selectivities now beat pgvector's overfetch-then-filter
tax, and two of three beat Milvus's near-parity number outright. The
hardest case (25% selectivity, deliberately matched to the original
baseline's category count) went from 4.43x on the first real
measurement to a 1.50x median — a real, multi-round optimization story:
an under-tuned threshold fixed with evidence, a genuine bottleneck found
and parallelized, one optimization (chunking) tried and correctly
reverted after real measurement showed it didn't help, and a cache-layout
fix that turned out to be the most effective single change. Nothing here
was guessed at or accepted on faith — every change was made because a
real measurement pointed at a specific cause, and every claim was
verified against another real measurement afterward, including the one
attempt that didn't work out.

## Status: Phase 5 — Interface & Hardening (network API complete)

The network-facing API — what everything since Phase 0 has been
building toward being usable *from outside a Rust process*.

**HTTP/JSON, not gRPC.** Chosen deliberately for Phase 5: curl-able with
zero codegen tooling, the easiest first target for a client library, and
a lower-friction way for anyone evaluating the project to try it. gRPC's
stronger typing and streaming support are real advantages worth
revisiting later if a concrete workload needs them — not a permanent
architectural decision, just the right starting point.

**Concurrency, carried through from Phase 3, not abandoned at the
network boundary.** The whole `Engine` is wrapped in
`Arc<tokio::sync::RwLock<Engine>>`, not a plain `Mutex`. Search/get/stats
handlers take a *read* lock (so multiple concurrent search requests
genuinely run in parallel); put/delete/build_index handlers take a
*write* lock (exclusive). A plain Mutex would have been simpler but
would have silently serialized reads against each other — throwing away
the concurrent-read property Phase 3 spent real effort proving, right at
the one boundary (the network) where it matters most to a real client.

**Endpoints:**

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/v1/records` | Insert one record |
| POST | `/v1/records/batch` | Insert many records (one WAL fsync — see Phase 2's `put_batch`) |
| GET | `/v1/records/:id` | Fetch a record |
| DELETE | `/v1/records/:id` | Soft-delete a record |
| POST | `/v1/index/build` | Build/rebuild the vector index |
| POST | `/v1/search` | Unfiltered k-NN search |
| POST | `/v1/search/filtered` | Filtered k-NN search (Phase 4's query fusion) |
| GET | `/v1/stats` | Live record count, index status |

**8 tests**, covering the full request lifecycle in-process via axum's
`oneshot` test harness (put→get roundtrip, delete→404, empty-vector→400,
search-before-index-built→400, and a full batch→build→search→filtered-search
end-to-end flow) — plus manually verified against a real, live server
process over real HTTP with `curl`, not just the in-process harness, to
confirm the whole stack (TCP bind, JSON parsing, routing, the shared
`RwLock<Engine>`) works outside of test-only shortcuts.

**Scope limits, stated plainly:** single collection per server process
(one `Engine`, one data directory) — no multi-tenancy yet. No auth, no
TLS, no rate limiting — this is the interface, not the hardening; the
"hardening" half of this phase's name (auth, rate limiting, anomaly
detection) is intentionally deferred to a later phase, discussed
separately and scoped down from an earlier, more expansive version of
that idea to something concrete and buildable.

**Run it (from source):**
```bash
cargo run --release --bin server -- ./data 8080
curl http://localhost:8080/health
```

**Run it (Docker — no Rust toolchain needed):**
```bash
docker compose up --build
curl http://localhost:8080/health
```
First build compiles from scratch (LTO makes this slow — a few minutes,
one-time cost). Data persists in a named Docker volume across container
restarts. **Verified on real hardware**: built successfully, served real
requests, and data survived a full `docker compose down` (container
completely torn down, not just stopped) followed by `docker compose up`
— confirming the volume mount, not just the process staying alive, is
what's keeping the data.

**This also finally unlocks the fair latency comparison deferred since
Phase 0**: `bench/scripts/bench_neurastore_http.py` benchmarks NeuraStore
over this real HTTP API, using the exact same methodology as
`bench_pgvector.py`/`bench_milvus.py` — so unfiltered latency numbers
are now on equal footing across all three engines for the first time.
See `bench/README.md` section 4.6 for how to run it.

**Fair (client-server) results — every metric now real, reproducible,
and resolved:**

| Metric | pgvector | Milvus | NeuraStore (HTTP) |
|---|---|---|---|
| Insert (vec/sec) | 1,633 | 2,545 | **15,649-17,927 median** (JSON/binary) |
| Unfiltered p50 | 2.81ms | 5.99ms | **2.04-2.81ms** (run-to-run) |
| Filtered p50 | 7.23ms | 6.41ms | **2.69-3.18ms** |
| Filter tax | 2.6x | 1.1x | **1.13-1.32x** |
| Recall@10 | 0.984 | 0.988 | 0.983 |

**Every number here is a genuine win or a tie**, and every one of them
survived being re-measured, not just asserted once: unfiltered latency
ties or beats pgvector's and clearly beats Milvus's; filtered latency
beats *both* baselines decisively; the filter tax matches or comes close
to Milvus's long-standing 1.1x while decisively beating pgvector's 2.6x;
insert throughput beats pgvector by roughly 9-11x. Recall is a
three-way tie.

**Insert throughput's story is worth telling in full — it's the
best example in this whole project of a wrong conclusion getting
caught and fixed instead of shipped.**

1. First measurement: 824 vec/sec — *behind* both baselines. Alarming,
   and wrong, though nobody knew that yet.
2. A real fix (batch size, `orjson`) brought it to 1,216 — still behind,
   a modest gain that didn't match the theory behind it.
3. Built a whole binary bulk-insert endpoint to fix an apparent
   server-side JSON-parsing bottleneck. Smoke-tested at ~2.65x faster.
4. Six controlled runs (3 JSON, 3 binary) showed *no real difference*
   between the two encodings — both showed the same strange pattern:
   fast on the first call, slow on every repeat. That ruled out the
   encoding format as the cause of anything.
5. Chased environmental causes next — OneDrive sync, background Docker
   containers running 23 hours from earlier baseline work. Both
   eliminated. The pattern persisted exactly the same.
6. **The actual cause, found by looking at the exact order of the
   numbers**: the benchmark script's server process was being reused
   across repeated calls instead of restarted. The first call hit a
   fresh, unindexed engine (fast — pure WAL writes). Every repeat call
   hit a server whose index was *already built* from the previous call,
   so those "fresh inserts" were secretly *updates* against a live
   HNSW index — a fundamentally heavier operation. Not noise. Not the
   machine. A test methodology bug, hiding in plain sight the whole time.
7. Fixed with `bench/scripts/clean_insert_benchmark.sh` — a genuinely
   fresh server and directory for every single run, no exceptions.
   Result: **15,649-17,927 vec/sec, consistently, no outliers, no
   bimodal split.** The "gap" to pgvector never existed. It was
   always this fast; the earlier numbers were measuring two different,
   silently-mixed things.

The honest lesson, worth stating plainly rather than just moving past
it: the original "824 vec/sec, behind pgvector" number *felt* real
enough to build a whole binary-protocol feature on top of, and that
feature turned out not to be necessary to fix the problem it was built
for (the real fix was a one-line test harness change). The binary
endpoint remains in the codebase as legitimate, correctness-verified
engineering — a reasonable thing to offer regardless — but it should be
understood as validated infrastructure, not as the thing that solved a
performance problem, because it didn't need to.

## Roadmap

| Phase | Focus | Status |
|---|---|---|
| 0 | Setup & baseline — WAL, memtable, crash recovery + pgvector/Milvus baseline numbers | ✅ complete — see `bench/README.md` for full results |
| 1 | Storage engine core — LSM flush to SSTables, hybrid row/columnar layout | ✅ complete — 22 tests passing, 100K-record scale test passing |
| 2 | Static vector index — HNSW on a fixed corpus, recall/latency vs. baselines | ✅ complete — recall@10 0.983 (competitive: pgvector 0.984, Milvus 0.988). Insert throughput 11,355 vec/sec — **beats both baselines** (pgvector 1,633, Milvus 2,545) after fixing a per-write fsync bottleneck via batched WAL writes. See `bench/README.md`. |
| 3 | **Incremental/streaming HNSW** — inserts into the graph without full rebuild, concurrent reads during writes. *The core wedge.* | ✅ complete and confirmed on real hardware — recall 0.785→0.983 across incremental growth (matches Phase 2's full-batch number), concurrency test passed 5x on real hardware. See the phase section above in this document. |
| 4 | Query fusion — push structured filters into HNSW traversal instead of overfetch-then-filter. **Target: match pgvector's ~2.8ms unfiltered p50 while keeping Milvus's ~1.1x (near-zero) filter tax instead of pgvector's ~2.6x.** | ✅ complete, confirmed on real hardware — **all 3 selectivities beat pgvector's 2.6x tax decisively** (1.50x median, 0.52x, 0.22x), 2 of 3 beat Milvus's 1.1x outright. Hardest case improved from 4.43x to 1.50x median across three root-caused optimization rounds, including one (chunking) correctly identified and reverted after real measurement showed it didn't help. See the phase section above in this document. |
| 5 | Interface & hardening — gRPC/HTTP API, load testing, benchmark report | ✅ HTTP/JSON API complete — 67 tests total (55 lib + 12 server). **Full fair client-server comparison done, every metric a real win or tie**: insert 15,649-17,927 vec/sec (9-11x pgvector, after finding and fixing a test methodology bug), unfiltered/filtered latency and filter tax all beat or tie both baselines. Load testing / hardening (auth, rate limiting) still ahead. See the phase section above in this document. |
| 6 | Usability — Docker, Python client, CLI | ✅ complete — all three verified on real hardware/live servers, not just written. 52 client-side tests (35 unit + 17 integration). See the phase section above in this document. |
| 7 | Hardening — auth, rate limiting, TLS, scoped anomaly detection | ✅ complete — all four pieces verified live on real hardware. 88 Rust tests, 41 client-side tests. Four real bugs found and fixed during verification (a Docker healthcheck, a Compose merge-semantics gotcha, and two anomaly-detection statistical bugs), not assumed away. See the phase section above in this document. |
| 8 | Architectural gaps — multi-collection, tombstone compaction, maybe gRPC | ✅ complete (except gRPC, deliberately deferred — no concrete need for it has come up) — tombstone compaction, multi-collection support (server + Python client + CLI), all verified live. 105 Rust tests, 52 Python client-side tests. Fully backward compatible — zero migration for existing deployments. See the phase section above in this document. |
| 9 | Distance metrics — cosine and dot product alongside L2 | ✅ complete — per-index metric, 11 metric tests, brute-force path honors the metric. Dot product does not guarantee a vector is its own nearest neighbor (MIPS property, documented). |
| 10 | Typed metadata — string/number/bool, numeric range filters (`gt/gte/lt/lte`) | ✅ complete — deliberate breaking on-disk format change (no production deployments). Python client and CLI updated. |
| 11 | Scale investigation + metadata-partitioned filtering (`PARTITIONING_DESIGN.md`) | 🔶 in progress — 1M-scale investigation done (filter tax 6.6–12.6x vs 1.13–1.32x at 10K, root cause measured). Step 1 (data structure, insert/delete/build/compact wiring) ✅, step 2 (query routing) ✅, step 3 (further tests) partly done, step 4 (real 1M benchmark) not yet run. |

## Reducing benchmark noise on Windows

If revisiting insert throughput (or any latency-sensitive measurement)
with more confidence than this project managed, these are the most
likely, most actionable sources of the ~19x run-to-run swings observed
— roughly ordered by how likely each is to matter, based on the pattern
actually seen (mostly consistent, occasional huge spikes):

1. **Check whether the project folder is inside a synced OneDrive
   folder.** On Windows 10/11, `Desktop`, `Documents`, and `Pictures`
   are often auto-synced to OneDrive by default — and this project's
   path (`~/desktop/projects/neurastore`) matches that pattern exactly.
   Every new WAL/SSTable file the engine writes would trigger a
   background upload attempt, which is a textbook explanation for
   "usually fine, occasionally much slower/faster." Check: Settings →
   Sync and back up → Manage sync settings (or right-click the OneDrive
   icon in the system tray). Either move the project outside any synced
   folder, or pause syncing while benchmarking.
2. **Add a Windows Defender exclusion for the project folder** (and any
   temp directory used for benchmark data). Settings → Update &
   Security → Windows Security → Virus & threat protection → Manage
   settings → Exclusions. Real-time antivirus scanning of newly
   created/modified files is a well-known, major source of I/O latency
   variance on Windows specifically — this project's benchmarks write a
   lot of new small files (WAL segments, SSTables) in quick succession,
   exactly the pattern that triggers repeated scanning.
3. **Close background applications** during benchmark runs — browsers,
   Docker Desktop (if pgvector/Milvus containers aren't needed for that
   specific test — check `docker compose ps` and stop what's unused),
   Slack and other Electron apps, IDE background indexing/search.
4. **Switch to the "High performance" (or equivalent) power plan**
   instead of "Balanced" — the default plan dynamically scales CPU
   frequency in ways that add real variance to CPU-bound benchmarks.
5. **Run each condition 3+ times and compare medians**, not single
   runs — this project's own experience is the best argument for this:
   several "findings" here only looked real until a second or third run
   contradicted them.

## Status: Phase 6 — Usability (complete)

Goal, stated plainly: a stranger should be able to `pip install` a
client, point it at a running server, and be querying NeuraStore in
five minutes — no Rust, no hand-built HTTP requests. All three planned
pieces are done and verified, not just written.

**Docker** (`Dockerfile`, `docker-compose.yml`) — run the server without
installing a Rust toolchain: `docker compose up --build`. **Verified on
real hardware**: image builds, container serves real requests, and data
correctly persists across a full `docker compose down` + `up` cycle
(confirming the volume mount, not just process uptime, keeps the data).

**Python client** (`client/python/`, package `neurastore-client`) — an
ergonomic wrapper (`NeuraStoreClient`) around the full HTTP API: insert,
batch insert (JSON or binary), get, delete, build_index, search,
search_filtered, stats. Only depends on `requests` — vectors are plain
lists, no numpy required. Translates HTTP status codes into a proper
exception hierarchy (`NotFoundError`, `BadRequestError`, `ServerError`,
`ConnectionError`) instead of leaking raw `requests` exceptions. Uses a
persistent `requests.Session` internally — not a style choice: skipping
this was directly responsible for a real ~2-second-per-request penalty
found earlier in this project's own benchmark tooling (Windows'
localhost-then-IPv6-fallback DNS behavior), and a client library
shouldn't hand that bug to everyone who uses it.

```bash
cd client/python
pip install -e .
```
```python
from neurastore_client import NeuraStoreClient
client = NeuraStoreClient("http://localhost:8080")
client.insert(1, [0.1, 0.2, 0.3], metadata={"category": "docs"})
client.build_index()
results = client.search([0.1, 0.2, 0.3], k=5)
```

**CLI** (`neurastore` command, installed by the same package) — a thin
wrapper over the same client, using only the standard library's
`argparse` to keep the install footprint small (no click/typer added
just for CLI polish). Every subcommand run end-to-end against a real
live server, not just unit-tested: health, insert, get, delete,
build-index, search, search-filtered, stats (text and `--json`), and
batch insert from a file — including confirming errors exit with status
1 and a clear stderr message instead of a Python traceback, so it's
safe to script against.

```bash
export NEURASTORE_URL=http://localhost:8080
neurastore insert --id 1 --vector 0.1,0.2,0.3 --metadata category=docs
neurastore build-index
neurastore search --vector 0.1,0.2,0.3 --k 5
```

**52 client-side tests total** (35 unit — client + CLI, mocked HTTP,
no server needed — + 17 integration/live-server tests across both
suites), on top of the 67 Rust tests from Phases 0-5. Every documented
example in this phase — the Python quickstart, every CLI command, the
Docker persistence cycle — was actually run against a real server, not
just written and assumed to work.

## Status: Phase 7 — Hardening (complete)

Right now the server has zero protection — anyone who can reach it over
the network has full read/write/delete access to everything. This phase
starts closing that, one real, tested piece at a time.

**API key authentication — done, verified live, backward compatible.**
Opt-in via `NEURASTORE_API_KEYS` (comma-separated) at server startup:

```bash
NEURASTORE_API_KEYS=my-secret-key,another-clients-key cargo run --release --bin server -- ./data 8080
```

With no keys configured (the default), the server runs exactly as
before — every existing example in this README still works with zero
changes. This is an explicit choice, not a silent gap: the server logs
a clear warning either way at startup, so running without auth is
something you can see you did, not something you discover later.

With keys configured, every `/v1/*` endpoint requires
`Authorization: Bearer <key>`. `/health` is deliberately exempt even
when auth is enabled — load balancers and orchestration health probes
need to reach it without credentials. Multiple keys can be configured
at once (one per client), so revoking one client's access doesn't
affect others.

8 new server-side tests (75 Rust tests total: 55 lib + 20 server),
covering: health bypasses auth, missing/wrong/correct keys, multiple
independent keys, write routes protected (not just reads), a malformed
`Authorization` header failing cleanly (401, not a 500), and the
no-keys-configured backward-compatibility case. Verified against real
running servers with real `curl` requests, both with and without auth
enabled, not just the in-process test harness.

**The Python client and CLI were updated in the same pass, not left
behind** — an auth-enabled server would otherwise be completely
unreachable from the tooling built in Phase 6:

```python
client = NeuraStoreClient("http://localhost:8080", api_key="my-secret-key")
```
```bash
export NEURASTORE_API_KEY=my-secret-key
neurastore stats
```

A new `AuthenticationError` exception joins the client's existing error
hierarchy. 6 new client-side tests (40 unit total, plus integration
tests across the client and CLI), plus a full real-world run — actual
CLI binary, actual live auth-enabled server — confirming the whole
chain works together, not just each piece in isolation.

**Rate limiting — done, verified live, a real design subtlety worth
knowing about.** Opt-in via `NEURASTORE_RATE_LIMIT_RPS` (requests per
second; `NEURASTORE_RATE_LIMIT_BURST` optionally overrides the default
burst of 2x the rate). Standard token-bucket algorithm, one bucket per
API key when auth is enabled, or one shared server-wide bucket when it
isn't (there's no cheap per-client identity without auth — a documented
simplification, not a silent gap).

The subtlety: auth and rate limiting are deliberately implemented as
**one combined check, not two independent middleware layers**. Two
layers would need rate limiting to see auth's *validated* result, not
just the raw header — keying limits by the raw provided key would let
an attacker bypass the limiter entirely by rotating the key string on
every request, since each new string gets a fresh bucket. Resolving
identity once, before either check runs, closes that gap and avoids
depending on tower's exact layer-ordering semantics being right.

7 new server tests (82 Rust tests total: 55 lib + 27 server) — including
one specifically checking that wrong-key requests always get a
consistent 401, never a mix of 401/429 that could leak bucket state to
an attacker. Verified live: burst limits enforced correctly, `/health`
never throttled, buckets refill correctly over time, and disabled (the
default) behaves exactly as before with zero rate limiting anywhere.

The Python client and CLI got a matching `RateLimitError` exception in
the same pass (41 client-side tests now).

**TLS — done, via reverse proxy, not built into the Rust server.
Fully verified on real hardware, including a real bug found and fixed
along the way.**

Deliberately not implemented as raw TLS termination inside axum
(`axum-server` + `rustls` would work, but duplicates what a reverse
proxy already does well, and adds real certificate-management
complexity to the app itself). Almost no production axum deployment
actually terminates TLS in-process — this follows that same standard
pattern instead of inventing a different one.

`deploy/Caddyfile` + `docker-compose.tls.yml` (an overlay on the base
`docker-compose.yml`, not a replacement) add
[Caddy](https://caddyserver.com/) as a TLS-terminating reverse proxy in
front of the server:

```bash
docker compose -f docker-compose.yml -f docker-compose.tls.yml up --build
```

The same two-line Caddy config handles both cases with zero code
changes: as shipped (`localhost`), Caddy automatically issues a
locally-trusted certificate via its own internal CA — no public domain
or manual cert generation needed for local testing. Swap `localhost`
for a real domain name and add an email address for a real, automatically-
renewing Let's Encrypt certificate in production — the Caddyfile shows
both forms.

**Two real bugs found and fixed during verification, not hidden:**
1. The Docker healthcheck (`curl -f http://localhost:8080/health`, run
   *inside* the container) had been silently failing since Phase 6 —
   `curl` was never actually installed in the minimal runtime image.
   Nothing depended on the healthcheck's actual pass/fail status until
   this TLS overlay's `depends_on: condition: service_healthy` finally
   checked it. Fixed by adding `curl` to the runtime image.
2. The overlay's `ports: []`, meant to remove the server's direct host
   port once Caddy is terminating TLS in front, silently did nothing —
   Docker Compose merges list-type fields like `ports` across override
   files by default, it doesn't replace them, so an empty list merged
   into the base file's `["8080:8080"]` had no effect. Fixed with the
   `!reset` YAML tag, which explicitly clears a merged list instead of
   appending to it. Confirmed live: after the fix, `curl https://localhost/health`
   still returns `ok` through Caddy, while the direct port is genuinely
   gone from the container (`docker compose ps` shows `8080/tcp` with
   no host-side `0.0.0.0:8080->` mapping at all).

**Anomaly detection — done, the scoped statistical version this project
committed to, not the expansive "AI security" framing set aside during
early planning. Two real bugs found via live testing, not just written
and assumed correct.**

Opt-in via `NEURASTORE_ANOMALY_DETECTION=1`. Tracks two exponentially-
weighted moving averages of request rate per client identity (same
concept as rate limiting's per-key buckets): a fast-reacting one and a
slow, established-baseline one. When the fast average significantly
exceeds the slow one — a real behavior change for *that specific
client*, not a fixed global threshold — it's logged clearly for a human
to review. **It never blocks a request.** A statistical detector will
have false positives (a legitimate bulk load looks identical to a
burst), and auto-rejecting on those would be worse than the problem
it's meant to catch — the same human-in-the-loop principle applied to
every security-adjacent decision in this project.

Two real, distinct bugs surfaced during live verification, both found
by noticing the reported numbers didn't make sense, not by assuming the
code was correct because it compiled and passed synthetic unit tests:

1. A brand-new client's very first request was being compared against
   itself as its own "previous" timestamp, producing a near-zero
   interval and an artificial ~1000/s rate spike baked permanently into
   that client's baseline from the start. Fixed by skipping rate
   estimation entirely on the first request — it only establishes a
   starting point; real estimation begins from the second request,
   where an actual interval exists between two real events.
2. After fixing that, a *steady, non-anomalous* request pattern started
   getting flagged anyway — a deterministic unit test
   (`steady_rate_requests_never_flagged`) caught this immediately. Root
   cause: the fast EWMA (which reacts quickly) and the slow EWMA (which
   represents an established baseline) both started from zero but
   converge at very different speeds, creating a persistent false
   "fast ≫ slow" gap during a client's early requests under perfectly
   normal load. Fixed by seeding both averages directly from the first
   real observed interval instead of both crawling up from a shared
   zero at mismatched rates.

10 new server tests (88 Rust tests total: 55 lib + 33 server), including
four testing the detector's statistical logic directly and
deterministically — time is passed in explicitly rather than read via
real `Instant::now()` + actual sleeping, since `Instant` has no public
constructor for an arbitrary point in time but `instant + Duration`
always works, giving fully deterministic, fast tests instead of flaky
ones dependent on real wall-clock timing. Verified live against a real
server too: an established ~1/s baseline, then a real burst, producing
exactly the expected flagged log lines with a now-plausible baseline
number — not the implausible ~20-35/s the first bug produced.

**Phase 7 is now complete**: authentication, rate limiting, TLS, and
scoped anomaly detection, every piece verified live on real hardware,
including four real bugs found and fixed along the way (the Docker
healthcheck, the Compose port-merge semantics, and these two anomaly-
detection bugs) rather than assumed away.

## Status: Phase 8 — Architectural Gaps (complete, except gRPC which remains deliberately deferred)

**Tombstone compaction — done, verified live, including a design
decision worth understanding, not just a feature to check off.**

Since Phase 3, every delete or update has left the old data behind
permanently — a tombstone on disk, a stale node in the HNSW graph,
neither ever reclaimed. Correct, but a long-running server just
accumulates waste indefinitely. `Engine::compact()` (via
`POST /v1/compact`, `neurastore compact`, or `client.compact()`) closes
this:

1. **Merges every on-disk SSTable into one**, dropping superseded
   (updated-over) record versions.
2. **Rebuilds the vector index**, if one exists, using whichever params
   were last used to build it — not silently reverting to defaults,
   which would have been a real, easy-to-miss regression for anyone
   using custom HNSW parameters.
3. **Flushes the memtable first** if anything's pending, so compaction
   always operates on the fullest possible picture.

**The one non-obvious design choice, worth stating plainly:** tombstones
are deliberately *kept* in the compacted output, not dropped, even
though after a full merge the record they shadow is already gone. This
is a crash-safety choice. If the process dies after the new compacted
file is written but before the old files are deleted, `Engine::open()`
loads both and merges them by position — if the tombstone weren't
there, a deleted record could briefly "reappear" from an older file in
that exact window. A tombstone is a few bytes; keeping it is a small,
permanent cost for a real correctness guarantee. A dedicated test
(`compacted_sstable_retains_tombstone_markers_not_just_absence`) reads
the compacted file directly to confirm this, rather than only checking
`get()` returns nothing — which would look identical whether the
tombstone survived or the record was simply never merged in.

10 new tests (98 Rust tests total: 63 lib + 35 server) plus 3 new
client-side tests. Verified live end-to-end: inserted records, updated
one, deleted another, compacted, and confirmed both the file count
dropped to one *and* the data stayed correct — including a case where
nothing had been flushed to disk yet at all (compaction correctly
flushed the memtable first, live, not just in a unit test).

**Multi-collection support — done, verified live, fully backward
compatible.** One server process can now serve many independent,
isolated collections — each with its own `Engine` (own WAL, own
SSTables, own vector index) — instead of exactly one.

Every existing route (`/v1/records`, `/v1/search`, etc.) keeps working
completely unchanged, operating on a "default" collection rooted at the
same top-level data directory every deployment has always used — zero
migration for anyone upgrading. New collections are addressed via
`/v1/collections/<name>/...` (same full operation set: records, batch
insert, search, filtered search, index build, compact, stats), created
lazily on first write, no separate setup step required — matching how
the default collection has never needed one either. `GET /v1/collections`
lists everything known, including collections created in a previous
run that haven't been touched again yet this session.

**Two real design decisions worth knowing about, not just the feature
itself:**
1. **The engineering approach was deliberately conservative.** Rather
   than refactor the existing, heavily-tested handlers to be
   collection-aware, every operation's core logic was extracted into a
   small shared `_impl` function, called by two thin wrappers — one for
   the original routes (unchanged behavior), one for the new
   collection-scoped routes. The existing routes' *registration* never
   changed at all. All 35 pre-existing server tests passed unmodified
   after this refactor, which is the real evidence it didn't quietly
   change anything.
2. **Collection names are tightly validated** (letters, digits,
   underscore, hyphen only) because a name becomes a directory name on
   disk — an unvalidated name like `../../etc` would be a real path
   traversal vulnerability, not a theoretical one. A dedicated test
   fires exactly that kind of name at the API and confirms it's
   rejected, not merely "hoped to be."

7 new server tests (105 Rust tests total: 63 lib + 42 server) — covering
real isolation (two collections, same id, genuinely separate records,
not a coincidental pass), confirming `default` reached through either
path shares one real engine instance rather than two racing ones,
listing, and the auth/security middleware applying to the new routes
exactly like the old ones. Verified live end-to-end too: original
routes untouched, a brand-new named collection created via a raw curl
call, real isolation between same-numbered records in different
collections, and the on-disk layout matching the design exactly
(`default`'s `wal.log` at the top level, `my_docs/wal.log` in its own
subdirectory).

**Client and CLI support for named collections — done, verified live.**
Every `NeuraStoreClient` method accepts an optional `collection`
argument (default `"default"`); the CLI gets a global `--collection`
flag and a `collections` subcommand. Every existing call site — every
method call without the new argument, every pre-existing CLI command
without the new flag — builds the exact same URLs as before this
change, verified by running all 23 pre-existing client tests and all 20
pre-existing CLI tests completely unmodified after adding it. 10 new
tests (52 client-side tests total). Verified live: default-collection
backward compatibility, a named collection created via `--collection`,
correct isolation between same-numbered records in different
collections, `collections` listing both, and the `NEURASTORE_COLLECTION`
environment variable working as an alternative to the flag.

**Remaining in this phase, lower priority:** evaluating whether gRPC is
ever actually worth adding alongside the existing HTTP/JSON API — no
concrete need for it has come up.

## Deliberately out of scope for now

Distribution/sharding, full SQL, multi-key transactions, replication.
Single-node, strongly-consistent, correctness-first — distribution gets
bolted on later once the engine underneath is trustworthy.

## Non-goals

This is not trying to beat every database on every axis. The bet is
narrow and specific: one engine for AI-native workloads that avoids the
sync-lag and overfetch problems of bolting a vector index onto a
general-purpose store.

## License & contributing

Apache 2.0 — see [`LICENSE`](./LICENSE). Chosen deliberately over a
more restrictive license (SSPL/AGPL) because the project has no users
yet: maximizing the odds that anyone tries it, contributes, or builds
on it matters more right now than pre-emptively defending a business
model that doesn't exist yet. Revisiting the license later, if a real
commercial threat materializes, is a well-worn path (see `PORTFOLIO.md`
for the fuller reasoning and the MongoDB/Elastic/Redis history behind
that judgment).

Contributions welcome — see [`CONTRIBUTING.md`](./CONTRIBUTING.md) for
setup, testing expectations, and what a good PR looks like here.
Security issues: see [`SECURITY.md`](./SECURITY.md) (please don't file
these as public issues). Community standards: [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md).

CI runs the full test suite (Rust + Python) on every push and PR —
see [`.github/workflows/ci.yml`](./.github/workflows/ci.yml). Not yet
verified against a real GitHub Actions run from this environment (no
way to trigger one from here) — flag anything that doesn't work as
written, same honest caveat as the original Dockerfile before it was
verified.

## Status: Phase 9 — Distance Metrics (complete)

The first of the honest competitive gaps named in `COMPARISON.md`'s
head-to-head against Pinecone/Milvus/pgvector: squared L2 was the
*only* distance metric available, full stop. Cosine similarity and dot
product (inner product) are now supported alongside it, selectable per
index build. This wasn't a checkbox feature — cosine specifically
matters in practice, since most modern text embedding models (OpenAI's,
most open-source ones) are trained to be compared by direction, not raw
Euclidean distance. Using L2 against them was closer to a correctness
gap than a stylistic limitation.

**Design**: `DistanceMetric` (`L2`, `Cosine`, `DotProduct`) is stored on
`HnswParams`, the same struct `Engine::compact()` already reused to
avoid silently reverting a rebuilt index to default parameters — metric
selection gets that same guarantee for free, not as a separate
mechanism. Every distance computation in the codebase routes through a
single dispatch function, `distance(a, b, metric)`, rather than call
sites picking a distance function directly — this is what makes build
and search structurally guaranteed to agree on which metric is in use.

**A real bug found and fixed during this work, not after shipping it**:
the filtered-search brute-force path (Phase 4's fallback for highly
selective filters) had its own *separate*, hardcoded squared-L2
computation, completely independent of the graph-traversal path. Before
this was caught, unfiltered search on a cosine-built index would have
correctly used cosine, while filtered search on the *same index* would
have silently stayed L2 forever — a real, serious correctness bug
between two code paths on the same index. Fixed by routing both through
the same `HnswIndex::distance_to()` accessor.

**A real, non-obvious property discovered by a test failing for the
right reason**: dot product does not guarantee a vector finds itself as
its own nearest neighbor, unlike L2 or cosine. Dot product rewards
magnitude as well as direction (`v . v = ||v||^2`), so a different
vector with larger magnitude and reasonable alignment can produce a
*higher* dot product than a vector's self-similarity. This is a known
property of Maximum Inner Product Search (MIPS), not a bug — an
initial test assumed "finds itself" should hold universally across all
three metrics, and a real failure (verified independently against a
Python/NumPy reference before touching the Rust code) caught the wrong
assumption. Documented directly on `DistanceMetric::DotProduct` so it
isn't mistaken for a regression later.

**HTTP API**: `POST /v1/index/build` now optionally accepts
`{"metric": "l2" | "cosine" | "dot_product"}`. Backward compatibility
was a real design constraint, not an afterthought — every existing
caller sends this endpoint zero body at all, and axum's `Json<T>`
extractor would reject a missing body outright. Fixed by accepting raw
`Bytes` and treating an empty body as the L2 default, only attempting
JSON parsing when a body is actually present.

**Tested**: 11 new library tests (including the corrected dot-product
test, and a regression guard specifically for the brute-force-path bug)
plus 4 new server tests, including one that proves the metric choice
changes real search rankings end-to-end over actual HTTP, not just
internally. 6 new client-side tests (Python client + CLI). 120 Rust
tests total (74 library, 46 server), 58 Python client-side tests.

**Verified live**, not just in the test harness: inserted three real
vectors (same direction, very different magnitudes, plus one close in
raw L2 terms), built with L2 (vector at magnitude 20 ranked farthest,
distance 361 — matching the exact expected squared difference), rebuilt
the same data with cosine (that same vector became one of the two
*closest* results, tied at distance 0.0) — a clean, textbook
demonstration of exactly why this capability matters, confirmed with
real HTTP requests and the actual installed CLI binary, not simulated.

## Status: Phase 10 — Richer Metadata Types (complete)

The second competitive gap from `COMPARISON.md`'s honest head-to-head:
metadata was string-only, meaning filtering could only ever be
exact-match equality on text. No numeric range queries ("price > 100"),
no boolean flags. Numbers and booleans are now first-class metadata
types, alongside strings, with range comparisons (`gt`/`gte`/`lt`/`lte`)
for numeric fields.

**A real, deliberate breaking change, stated plainly rather than
hidden**: this changes the on-disk binary format for stored metadata.
Existing SSTable files written before this change do not deserialize
correctly afterward. Made now, not later, specifically because
NeuraStore has no real production deployments yet — this is the right
time to make a storage-format change, before anyone has real data
depending on the old one.

**A real, load-bearing discovery made by testing before writing the
rest of the system around an untested assumption**: the natural design
for JSON-friendly typed metadata was a `#[serde(untagged)]` enum (so
JSON looks like `"docs"`, `29.99`, `true` instead of a tagged wrapper).
Verified empirically before committing to it: an untagged enum
serializes fine via bincode but **fails on every single deserialize**
with `DeserializeAnyNotSupported`, because bincode is a
non-self-describing format and untagged deserialization needs to try
each variant in turn against the byte stream, which a sequential reader
structurally cannot do. Caught with a five-line standalone test before
any of the rest of this phase was built on top of the wrong assumption.
Fixed by keeping the internal `MetadataValue` a normal tagged enum
(bincode-correct) and doing the untagged-JSON conversion explicitly at
the HTTP boundary instead, where it belongs.

**Design**: `MetadataValue` (`String`, `Number(f64)`, `Bool`) replaces
the old `HashMap<String, String>` metadata type throughout the storage
and index layers. The existing per-field inverted index (`field_index`,
built for string-only equality lookups) keeps working for equality
against *any* type via a type-tagged canonical string key — deliberately
tested directly: the string `"42"` and the number `42` must never
collide just because they'd stringify to the same text, and a dedicated
test proves they don't. Range queries reuse the HNSW search layer's
existing general predicate closure (`Fn(usize) -> bool`) almost for
free — it already supported arbitrary predicates, not just materialized
candidate lists, so no new graph-traversal plumbing was needed. **A
deliberate, documented scope boundary**: only equality gets the fast
selective-candidate path via `field_index`; range queries always go
through graph traversal, since there's no sorted numeric index yet for
efficient range candidate generation. Correct, just without that extra
optimization for now — a reasonable place to stop for this pass, not an
oversight.

**HTTP API**: `POST /v1/search/filtered` gained an optional `op` field
(`"eq"` default, or `"gt"`/`"gte"`/`"lt"`/`"lte"`) — omitting it entirely
preserves the exact pre-Phase-10 request shape and behavior. `PutRequest`
and batch insert now accept natural JSON values (`"docs"`, `29.99`,
`true`) for metadata instead of forcing everything through strings;
arrays, nested objects, and null get a clear 400 instead of silent
coercion or a panic.

**Tested**: 8 new library tests (including the string/number
canonical-key collision guard and a range query exercised through the
broad graph-traversal path specifically, not just the trivial case) and
6 new server tests (typed insert/retrieve over HTTP, range queries
end-to-end, explicit backward-compatibility confirmation with the old
no-`op` request shape, and two error-handling cases). 6 new client-side
tests (typed metadata serialization, the `op` parameter, and CLI type
inference from plain-text `key=value` pairs). 134 Rust tests total (82
library, 52 server), 63 Python client-side tests.

**Verified live end-to-end, not just in the test harness**: inserted
records with mixed string/number/bool metadata over real HTTP, fetched
them back and confirmed the types round-tripped as natural JSON (not
stringified), ran a real numeric range filter and a real boolean filter
and confirmed correct results, confirmed the pre-Phase-10 request shape
still works unchanged, confirmed a range op against a non-numeric field
returns a clear error instead of silently matching nothing or crashing
— and, critically, **killed the server process and restarted it against
the same data directory**, confirming the new tagged-enum storage
format survives a real disk round-trip through the actual WAL/SSTable
pipeline, not just an in-memory session. Repeated the full workflow
again through the actual installed CLI binary with identical results.

## Investigation: real scale testing at 1M vectors (in progress, real problem found)

Every benchmark in this project up to this point ran at ~10K records
(siftsmall) — every honest-gaps document carried the same
"untested past that scale" caveat. Rather than build a second HNSW
index type (IVF) speculatively against an assumed scale problem, tested
the assumption directly first: real texmex SIFT-1M corpus (1,000,000
real embeddings), same `bench_neurastore` binary used throughout this
project's benchmarking.

**A real bug found and fixed before the real test could even run**:
`bench_neurastore.rs` hardcoded its dataset file prefix to
`"siftsmall_"` regardless of which directory was passed. The real
sift1m extraction produces files prefixed `sift_`, not `sift1m_` or
`siftsmall_` -- this would have silently failed after a 500MB download
if not caught first. Fixed by deriving the prefix from the dataset
directory's own basename, matching how `prepare_dataset.py` already
lays out every SIFT-family dataset. Verified against both naming
conventions with a small hand-built `.fvecs`/`.ivecs` fixture before
trusting it with the real download.

**A smaller, sandbox-feasible test first, to validate methodology before
the real one**: the sandbox environment used for most of this project's
development has no network access to the SIFT corpus host (confirmed:
direct connection attempt times out, blocked by sandbox egress
restrictions) and only 1 CPU core / ~3.7GB RAM -- not enough to
complete a real 1M build in reasonable time. Generated a 200K-vector
synthetic dataset (dim=128, matching real SIFT dimensionality) instead,
specifically to validate the benchmark methodology and get directional
build-time/memory data, while being explicit that its recall number
would be meaningless (the same, already-documented Phase 0 finding:
unstructured synthetic Gaussian vectors cause recall collapse from the
curse of dimensionality, unrelated to any real engine problem).
First memory-measurement attempt was itself buggy (a process-tracking
error produced an obviously-wrong 1.9MB reading) -- caught by sanity-checking
the number against the known data size before reporting it, not
reported as-is. Corrected measurement: 618MB peak RSS for 200K vectors,
a real, plausible number. HNSW build time for 160K vectors: ~150s on
one core.

**The real result, on the user's own machine (more cores/RAM than the
sandbox), 1,000,000 real SIFT vectors**:

| Metric | 10K scale (established) | 1M scale (just measured) |
|---|---|---|
| Recall@10 | 0.983 | 0.825 |
| Filter tax | 1.13-1.32x | **12.62x** |
| Insert throughput (batched) | competitive | held up: 21,833 vec/sec |
| HNSW build time (800K vectors) | seconds | ~1,083s (~18 min) |
| Incremental insert throughput (post-build) | -- | 449 vec/sec |

**A genuine, useful cross-check**: the sandbox's 200K synthetic test's
incremental-insert-throughput prediction (~380-435 vec/sec, from a run
whose recall number was already known to be meaningless) landed almost
exactly on the real 1M result (449 vec/sec) -- confirming the cheaper
synthetic test's *structural* signal was trustworthy even where its
*recall* signal deliberately wasn't trusted.

**The real problem, reported in full, not softened**: recall dropped
from 0.983 to 0.825, and the filter tax -- this project's central,
headline claim -- degraded from 1.13-1.32x to 12.62x, worse than
pgvector's own tax measured at only 10K scale. This is a direct,
material regression in the property this whole project was built
around, at a scale that matters.

**Working hypothesis, explicitly not yet confirmed**: `ef_search` (40)
and the filtered-search visit cap (`MAX_FILTERED_VISITS = 20,000`, see
`vector_index.rs`) are both fixed constants, matched to the pgvector/Milvus
baseline methodology at 10K scale. At 1M records with a ~25%-selectivity
filter (~250,000 matching candidates), a 20,000-node visit budget may
not be enough of the graph to find good matches efficiently at 100x the
scale these constants were ever tuned against. A plausible, related
factor: Phase 2 already documented a real, unfixed HNSW property
(`hnsw::tests::sparse_clusters_can_strand_a_whole_cluster_from_the_entry_point`)
-- sparse upper-layer graph connectivity stranding whole clusters from
the entry point -- which would plausibly worsen, not improve, as the
graph grows, since upper-layer density relative to total node count
thins out at scale.

**Diagnostic run 1 (ef_search 40 -> 200, single-variable test, MAX_FILTERED_VISITS
left untouched), real result on the user's machine**:

| Metric | ef_search=40 | ef_search=200 | 10K baseline |
|---|---|---|---|
| Unfiltered recall@10 | 0.825 | **0.941** | 0.983 |
| Filter tax | 12.62x | **6.59x** | 1.13-1.32x |
| Unfiltered p50 latency | 0.575ms | 1.908ms | sub-ms |
| Filtered p50 latency | 7.429ms | 13.742ms | -- |

**Confirmed**: `ef_search=40` was genuinely too small a search budget at
1M scale -- recall recovered 73% of the gap to the 10K baseline, and
the filter tax nearly halved, both real, substantial, single-variable
effects, not noise.

**Not fully resolved**: even at 5x the original `ef_search`, recall is
still short of 0.983 and the filter tax (6.59x) is still roughly 5x
worse than the actual headline number and still worse than pgvector's
own tax at 10K scale. `ef_search` alone does not fully explain the
regression -- a second factor remains, most likely
`MAX_FILTERED_VISITS` (untouched by this test, and specific to the
filtered path only) or a real, scale-dependent graph-connectivity cost.

**One number flagged as probably noise, not signal, rather than quietly
accepted**: build time rose from 1,083s to 1,470s between these two
runs. Build time is governed by `ef_construction` (fixed at 64,
untouched by this test) -- `ef_search` is query-time only and has no
causal path to affecting build time. Most likely ordinary variance on
a real, shared machine, not a real finding -- noted rather than
silently treated as meaningful.

**Diagnostic run 2 (`max_visits` 20,000 -> 100,000, `ef_search=200` held
constant from diagnostic 1), real result on the user's machine**:

| Metric | max_visits=20,000 | max_visits=100,000 |
|---|---|---|
| Unfiltered p50 (filter-tax comparison) | 2.086ms | 2.136ms (+2.4%, noise-level) |
| Filtered p50 | 13.742ms | 15.422ms (+12.2%, real, not noise) |
| Filter tax | 6.59x | **7.22x (worse, not better)** |
| Unfiltered recall@10 | 0.941 | 0.941 (unchanged, expected -- `max_visits` only touches the filtered path) |

**`MAX_FILTERED_VISITS` is ruled out as a real driver of the regression**
-- a genuinely useful negative result, not a dead end. A 5x larger visit
budget produced no recall or tax improvement, and the filtered path
actually got measurably slower while the unfiltered baseline barely
moved. The graph traversal isn't finding better matches by exploring
more of the graph at 1M scale -- it's doing more work for a similar
outcome. Both of the "just turn up a runtime constant" hypotheses are
now exhausted; what remains is more structural.

**A third hypothesis, tested cheaply in the sandbox before touching any
production code**: rather than the *number* of nodes visited, is the
*cost per visited node* itself the bottleneck? The filtered-search
closure (`vector_index.rs`) does a `HashSet` lookup plus a per-record,
string-keyed `HashMap::get()` on every single node the traversal
touches. A standalone microbenchmark, built specifically to match the
real closure's exact shape (not an idealized best case), measured std
`HashMap`'s default SipHash at ~86.5ns/call versus `FxHashMap`'s
~41.1ns/call for the identical multi-field lookup -- a real, consistent
~2.1x per-call difference, confirmed with real numbers before writing
any production code, matching the same discipline as testing
`#[serde(untagged)]` against bincode in Phase 10 before building on top
of an untested assumption.

**Fix implemented, confined entirely to `VectorIndex`'s private
internals**: `metadata` and `field_index` now use `FxHashMap` instead
of `std::collections::HashMap`. SipHash's DoS-resistance is irrelevant
here -- these are internal field names, never attacker-controlled input
landing directly in a hash table. The public API is unchanged: `insert`
still takes `&HashMap<String, MetadataValue>` (the std type, matching
`Record`'s own type), converted into the internal `FxHashMap`
representation at insert time -- a one-time per-insert cost, not a
per-query one. 136 Rust tests re-verified passing, zero behavior
change, zero public API change -- a real, low-risk, well-justified
optimization, not a speculative rewrite.

**Diagnostic run 3 (`FxHashMap` fix, same `ef_search=200`, `max_visits`
back at its default 20,000), real result on the user's machine**:

| Metric | Before fix (diagnostic 1) | After `FxHashMap` fix |
|---|---|---|
| Unfiltered p50 (filter-tax comparison) | 2.086ms | 2.274ms (+9%) |
| Filtered p50 | 13.742ms | 15.201ms (+10.6%) |
| Filter tax | 6.59x | 6.68x (+1.4% -- essentially unchanged) |

**Ruled out.** The tax barely moved, and critically, *unfiltered*
latency (which the hasher change cannot possibly affect -- unfiltered
search never touches `metadata`/`field_index`) moved by almost the same
proportion as filtered latency. That's a strong tell this run's
higher numbers across the board are ordinary system variance on a real,
shared machine, not a real effect of the fix. The microbenchmark's
~2.1x per-call differential was real and honestly measured -- it just
didn't translate into a measurable end-to-end improvement once folded
into everything else the real traversal does.

**Where this investigation honestly stands after three real,
independently tested hypotheses**: `ef_search` -- confirmed real,
substantial, partial fix. `MAX_FILTERED_VISITS` -- ruled out, no help.
Per-node hashing cost -- ruled out, no measurable end-to-end effect
despite a real isolated microbenchmark differential. Every cheap,
plausible, quickly-testable explanation has now been genuinely
exhausted across four full 1M-scale benchmark runs, each a real,
substantial time cost on real hardware.

**What's left is a different, bigger kind of work, not a fifth quick
test**: the remaining, most likely explanation is something structural
in how the graph traversal behaves under a broad-selectivity filter at
1M+ scale -- most plausibly connected to the already-documented Phase 2
property (`sparse_clusters_can_strand_a_whole_cluster_from_the_entry_point`).
Confirming that would need real profiling instrumentation -- counting
actual wasted visits during a filtered traversal, or otherwise
characterizing where the traversal's budget is actually being spent --
not another constant tweak. This is a legitimate, honest stopping point
for the quick-diagnostic phase of this investigation: three real
hypotheses tested and resolved (one partial fix, two clean negatives),
left here as a documented, known limitation rather than pursued further
without a more substantial, dedicated investment. A wrong number
quietly corrected is a worse pattern than a real problem reported
honestly -- and so is quietly abandoning an investigation without
recording where it actually got to.

## Investigation continued: real profiling instrumentation, chasing the structural hypothesis

Three cheap hypotheses exhausted, the deliberate next step was real
instrumentation rather than another constant tweak -- specifically
built to answer the open question directly: is the traversal
*exhausting its visit budget* looking for matches (consistent with a
genuine "hard to find enough matches" cost), or is it *wasting effort*
exploring non-matching regions of the graph (consistent with the Phase
2 cluster-stranding hypothesis)?

**Design, confirmed non-invasive before writing it**: `search_layer`'s
filter closure is invoked exactly once per newly-discovered node (only
inside `if visited.insert(neighbor_id)`), confirmed by reading the
traversal loop directly before assuming it. This meant the
instrumentation could be built entirely by *wrapping* the existing
filter closure with `Rc<Cell<usize>>` counters, at the calling layer --
zero changes needed to `search_layer`'s core traversal logic itself.

**`VectorIndex::search_filtered_with_stats`** (new, diagnostic-only,
same pattern as `search_filtered_with_max_visits` before it -- not
wired through the HTTP API/client/CLI) returns both the search results
and a `FilteredSearchStats { nodes_visited, nodes_matched }`. Reports
zero for both when the brute-force fast path is taken instead (stats
aren't meaningful there), rather than a misleading nonzero number.
Wired through to `Engine::search_knn_filtered_with_stats` and a new
"Structural diagnostic" section in `bench_neurastore.rs`'s Phase 4
output, run as a separate pass *after* the timed latency measurements
so the instrumentation's own small overhead never touches the numbers
the filter tax is computed from.

**The key signal this produces**: `nodes_matched / nodes_visited` (the
observed hit rate) compared against the filter's actual base
selectivity (~25% for the real benchmark). Close to 25% means the
traversal explores roughly randomly with respect to the filter -- the
tax is then largely an inherent cost of needing more raw visits to
accumulate enough matches, not evidence of the traversal getting lost.
Well below 25% would be real evidence of systematic waste, consistent
with cluster-stranding.

**Tested carefully before trusting it**: 3 new library tests, including
one confirming the instrumented version returns byte-identical results
to the uninstrumented version (the wrapper must not change behavior),
one confirming it correctly reports zero on the brute-force fast path,
and one against a fully-known synthetic dataset. A real bug was caught
in the *tests themselves*, not the implementation, while writing this:
the first dataset sizes chosen (1,000-1,500 records at 25% selectivity)
produced candidate counts of 250-375 -- nowhere near
`BRUTE_FORCE_THRESHOLD`'s 3,000, an arithmetic mistake (confusing a
*percentage* with the *absolute count* the threshold actually checks).
Both tests failed correctly, for the right reason, and were fixed by
sizing the datasets the same way the existing
`search_filtered_matches_brute_force_ground_truth_when_broad` test
already does -- 16,000 records at 25% selectivity, ~4,000 candidates,
comfortable margin above the threshold. 139 Rust tests total.

**Smoke-tested against the real binary before handing off**: a small
synthetic fixture (20,000 records, dim=32) produced clean, sensible,
interpretable output -- mean 6,860 of a 20,000 visit budget (not
saturating it), hit rate 25.0% (essentially exact against the ~25% base
selectivity). This confirms the instrumentation works correctly and is
informative, but the result on small synthetic data doesn't answer the
real question -- what matters is whether this same pattern (or a very
different one) holds at real 1M SIFT scale, under the exact conditions
that produced the original regression.

**Next step, not yet run**: `cargo run --release --bin bench_neurastore
-- bench/data/sift 10 200` (the same confirmed `ef_search=200`, default
`max_visits`, on the same real corpus as every prior diagnostic in this
investigation) -- now with the structural diagnostic section reporting
real visit/hit-rate numbers at 1M scale. If the hit rate stays close to
~25%, that's real evidence pointing away from the cluster-stranding
hypothesis and toward "predicate-in-traversal filtering has an
inherent, architecture-level cost at this scale" -- a different kind of
finding than a bug, and one with different implications for what (if
anything) is worth building next. If the hit rate is well below 25%,
or a large fraction of queries are saturating the visit budget, that's
real, direct evidence for the cluster-stranding hypothesis specifically,
not just a plausible guess. Left here, unresolved, on purpose -- the
same discipline as every other finding in this document.

## Investigation resolved: real cause found, and it's not a bug

The real 1M-scale result, on the user's machine, real SIFT data:

| Metric | Value |
|---|---|
| Nodes visited per filtered query | mean=7,808, p50=7,999 (of a 20,000 budget) |
| Queries hitting >=95% of the visit budget | 0/10,000 (0.0%) |
| Hit rate (nodes_matched / nodes_visited) | mean=25.0%, p50=25.0% |
| Base filter selectivity | ~25% |

**The cluster-stranding hypothesis is decisively ruled out** -- not by
inference this time, by direct measurement. If the traversal were
getting systematically lost in non-matching regions of the graph, hit
rate would sit well below the ~25% base selectivity. It doesn't -- it
tracks it almost exactly, and no query is anywhere near exhausting its
visit budget. The graph's connectivity is fine.

**The real, honest explanation**: needing `ef` *matching* results when
only 1-in-4 visited nodes actually match means the traversal
structurally needs roughly 4x the visits an equivalent unfiltered
search would need to reach the same number of useful candidates --
each visit carrying its own real distance computation and traversal
cost. This is not a defect. It is the actual, inherent cost of pushing
a moderately-selective predicate directly into HNSW graph traversal,
and it explains why the tax was small at 10K scale (small absolute
visit counts either way, so a 4x multiplier costs little in absolute
terms) and large at 1M scale (the same multiplier now applied to a much
larger base, so the absolute extra cost -- and its latency -- is much
larger too). The scale investigation didn't find a bug hiding in the
codebase. It found a real, honest, previously-undocumented limit on how
far the current predicate-in-traversal architecture scales for
moderately-selective filters -- which is exactly the kind of finding
worth having, even though it isn't the one that was hoped for at the
start.

**What this changes about the roadmap, honestly**: `ef_search`,
`MAX_FILTERED_VISITS`, and per-node hashing cost were all real,
worthwhile things to rule out, and ruling them out with actual evidence
is what makes this conclusion trustworthy rather than a guess. What
would actually address this -- not committed to here, just named
honestly -- is a genuinely different algorithmic approach for
moderate-selectivity filters at scale, most plausibly a real
metadata-partitioned or filtered-index structure rather than a pure
predicate-during-traversal one. That's a much better-justified case for
a second index type (IVF, previously deprioritized for lacking a
concrete driver) than existed before this investigation started --
there is now real, measured evidence of exactly the access pattern
that needs it, not just a hypothetical one.

**Five full 1M-scale benchmark runs, real machine time, real findings
at every step**: `ef_search` too small at scale (confirmed, partial
fix), `MAX_FILTERED_VISITS` (ruled out), per-node hashing cost (ruled
out), and now the actual structural cause (confirmed, not a bug).
Documented in full, nothing softened or hidden at any step -- including
the steps that didn't pan out.

## Pursuing the metadata-partitioned direction: a cheap test before the big architecture

The resolved investigation made a real, evidence-based case for a
metadata-partitioned filtering architecture (a second index type, or
similar) -- but that's a large, complex, multi-week undertaking.
Before committing to it, a much cheaper question, handed to us for
free by the same profiling data: is a *parallelized brute-force scan*
over the ~250,000 candidates a 25%-selectivity filter produces at 1M
scale actually faster than ~7,800 graph-traversal visits, each
carrying real overhead (heap operations, neighbor-list dereferencing,
hashing) beyond its distance computation? The brute-force path already
exists, is already tested, and is already parallelized via rayon -- it
was just never tried at this candidate scale, because
`BRUTE_FORCE_THRESHOLD` (3,000) was tuned once, early in Phase 4,
against much smaller data.

**`BRUTE_FORCE_THRESHOLD` made a testable parameter**, same pattern as
`MAX_FILTERED_VISITS` before it: `search_filtered_with_max_visits_and_threshold`
and `search_filtered_with_stats` (extended) now accept it explicitly,
wired through `Engine` and a new 6th `bench_neurastore.rs` CLI
argument. `search_filtered` (the public, HTTP-facing function) is
unchanged -- still defaults to the constant. 5 new library tests,
including one proving the two code paths (brute-force and
graph-traversal) genuinely agree on results for the same query and
data, not just that the routing compiles. 141 Rust tests total.

**Smoke-tested on small synthetic data before handing off**: raising
the threshold past a 5,000-candidate filter (25% of 20,000 synthetic
records) correctly routed all 30 test queries to the brute-force path,
and the filter tax dropped from ~4.6x to **0.27x** -- filtered search
became faster than unfiltered. Not the real answer (5,000 candidates on
tiny synthetic data isn't 250,000 on real SIFT-1M), but a genuinely
promising directional signal worth taking to the real test.

**Next step, not yet run**: `cargo run --release --bin bench_neurastore
-- bench/data/sift 10 200 4 20000 300000` (threshold comfortably above
the ~250,000 real candidate count) on the real 1M corpus. If the tax
drops substantially, raising `BRUTE_FORCE_THRESHOLD` (with proper
memory/scaling caveats for very large candidate sets, still to be
worked out) may be a far simpler, far cheaper fix than a whole new
partitioned architecture. If it doesn't help -- or helps less than
hoped -- that's real, decisive evidence in favor of actually building
the bigger architecture, not just a hunch. Left here, unresolved, on
purpose -- the same discipline as every other finding in this document.

## Resolved: the cheap fix doesn't work, and now we know exactly why

The real 1M-scale result, threshold raised to 300,000 (comfortably
above the real ~250,000-candidate count -- confirmed all 10,000
queries actually took the brute-force path):

| Metric | Graph traversal (best case, `ef_search=200`) | Brute force (`threshold=300,000`) |
|---|---|---|
| Filter tax | 6.59x | **14.21x (worse)** |
| Filtered p50 | ~14ms | 38.653ms |

**A clean, decisive negative** -- the opposite of what the small-scale
synthetic smoke test suggested, and worth being honest about exactly
why the smoke test misled rather than quietly moving past it. At 5,000
candidates (the smoke test), brute force examines a small enough set
that its simplicity wins outright. At 250,000 real candidates, "examine
every candidate" means roughly 32 million distance computations per
query -- over 32x more raw floating-point work than the ~7,800 the
graph traversal actually needs, since the entire point of graph
traversal is to *avoid* examining every candidate. Parallelism across a
handful of CPU cores cannot close a 32x gap in raw work. The smoke
test's regime (small candidate counts) and the real regime (250,000
candidates) sit on opposite sides of where that tradeoff flips, and
only the real test could reveal which side the actual 1M-scale problem
falls on.

**Every cheap hypothesis is now genuinely exhausted**, not just the
tuning-constant ones: `ef_search` (real, partial fix),
`MAX_FILTERED_VISITS` (ruled out), per-node hashing cost (ruled out),
and now raising `BRUTE_FORCE_THRESHOLD` (ruled out, decisively worse).
Six full 1M-scale benchmark runs across this whole investigation, real
machine time at every step, and the graph-traversal approach --
despite its real, now-understood ~4x-visit-multiplier cost -- remains
the better of the two existing strategies at this candidate scale by a
wide margin.

**What this means for the roadmap, with real confidence now, not just
a hunch**: a metadata-partitioned filtering architecture (or an
equivalent real algorithmic change -- not a threshold, not a hasher, not
a bigger budget) is genuinely the right next direction, because every
cheaper alternative that could have made it unnecessary has now been
tested and ruled out with real evidence. This is exactly the
disciplined path a real architectural investment should take: prove the
cheap fixes don't work before spending weeks on the expensive one, so
the expensive one is backed by evidence instead of intuition.

**Design worked out, not yet implemented**: see
[`PARTITIONING_DESIGN.md`](./PARTITIONING_DESIGN.md) for the full,
scoped design of a metadata-partitioned filtering structure -- what's
in scope for a first pass (one explicit partition key, equality filters
only, a hard cardinality cap), what's deliberately deferred (range
queries on the partition key, multiple simultaneous keys, high-
cardinality fields), and the real, stated cost (partitioned records
live in two graphs, not one -- roughly 2x memory for those records
specifically). Not wired through the HTTP API until the core mechanism
is built and proven at real 1M scale, same reasoning as every
diagnostic-only function added throughout this investigation.

## Status: Metadata-partitioned filtering, step 1 of 4 (complete)

Step 1 of `PARTITIONING_DESIGN.md`: the data structure and
insert/delete/compact wiring, no query routing yet.

`PartitionConfig` and a minimal `Partition` struct (`{ hnsw,
tombstoned }` -- deliberately not a full second `VectorIndex`, since a
partition doesn't need its own `field_index` or per-record metadata
storage) added to `VectorIndex`. Insert routes a record into its
partition's sub-graph in addition to the existing global insert, which
is unchanged. Delete tombstones in both. An update (re-insert of an
existing id with a different partition value) correctly tombstones the
old partition's node and creates a new one in the new partition.

**A real design question resolved before writing code, not
discovered after**: does `compact()` need its own partition-rebuild
logic? No -- `compact()` already rebuilds via `scan_live()` +
`VectorIndex::build()`, and `build()` is just a loop calling `insert()`
per record. Getting `insert()`'s partition routing right means
`build()` and therefore `compact()` are correct automatically, with
zero separate compaction-specific code. Verified, not assumed: a
dedicated test builds a `VectorIndex` directly with a partition key
configured and confirms the resulting partitions match expectations
exactly.

**The gap this project has hit before, checked for directly this
time**: `HnswParams` reuse across `compact()` needed its own dedicated
fix and test earlier in this project
(`compact_rebuilds_index_when_one_exists_using_previously_used_params`).
The same shape of gap was possible here -- `Engine` forgetting
`partition_key` across a rebuild and silently reverting to
unpartitioned behavior. Fixed by tracking `partition_key` on `Engine`
the same way `index_params` already is, and proven with a dedicated
test (`compact_preserves_partition_key_across_rebuild_same_as_hnsw_params`)
before considering this done, not assumed correct because the
mechanism looks similar to the existing one.

**Backward compatibility, proven not assumed**: `build()`/`empty()`'s
signatures changed (new `Option<PartitionConfig>` parameter) --
checked first that there was exactly one external call site
(`engine.rs`) before making the change, then confirmed all 89
pre-existing tests pass completely unmodified with `partition_key:
None` passed through everywhere. The cardinality cap is a real,
tested guarantee, not just documented intent: a dedicated test
confirms a value beyond the cap is refused a partition but stays fully
searchable via the existing global-index path -- no silent coverage
gap.

**8 new tests** (7 in `vector_index.rs` covering partition isolation,
the field-absent case, cardinality-cap refusal, delete/update
tombstoning in both structures, and direct `build()`-from-snapshot
correctness; 1 at the `Engine` level proving the `compact()` +
`partition_key` interaction end-to-end through the public API). **149
Rust tests total.**

**Not yet done, and not pretended to be**: query routing (step 2) --
a filtered equality query on the partitioned field still uses the
existing predicate-in-traversal path, unchanged, even when a matching
partition already exists and contains exactly the right records. The
whole point of this architecture -- eliminating the ~4x-visit cost the
1M-scale investigation measured -- doesn't happen yet. That's next.


### Partitioning step 2: query routing

Equality filters on the configured partition field now route to that
value's own sub-graph when the candidate set exceeds the brute-force
threshold; everything else is unchanged. 6 new tests, 155 Rust tests
passing (103 lib + 52 server). Routing recall is checked against exact
brute force on a synthetic 16K set only. No 1M-scale number exists yet;
step 4 (the real benchmark) decides whether this was worth building.
`bench_neurastore` accepts a 7th positional argument `partition`.

### Partitioning step 4, run 1 (SIFT-1M, ef_search=40, partition on `category`)

Measured on the user's machine: filter tax **4.59x** (filtered p50 3.681ms
vs unfiltered p50 0.802ms), down from 12.62x at the same ef_search without
partitioning. Unfiltered recall@10 0.798 post-growth (earlier ef=40 run
0.825; partitioning does not touch the global graph, but the shared RNG
stream changed, so the graph differs slightly). Costs, stated plainly:
HNSW build 3,834s vs 1,087-1,210s before (about 3.2-3.5x); streamed
inserts 67.6 vec/sec vs 320-441 before (about 5-6x slower), with p99
162ms and a 5.2s max. Results were still 4.59x, not near the 10K headline,
because the first implementation built the full candidate list from
`field_index` (about 250K ids per query) before routing. Routing now runs
first, using the partition's own live count. Verified so far only by the
test suite (103 lib tests) and an 80K-vector synthetic timing (routed
0.305ms vs unfiltered 0.457ms). The 1M re-run has not happened yet.

### Partitioning step 4, run 2 (routing before candidate-list build)

Same command and dataset as run 1. Filtered p50 **1.873ms** (run 1: 3.681ms).
Reported filter tax 0.57x (filtered 1.873ms / unfiltered 3.287ms), but that
ratio is NOT a clean headline: the machine was visibly noisier this run
(batched insert 13.6K vs 22.2K vec/s; unfiltered p50 drifted 1.158ms ->
1.946ms -> 3.287ms across phases of one process, against 0.636-0.802ms in
run 1, with p99s up to 83ms). The honest statement: the filtered path now
costs about the same as or less than an unfiltered query (a partition graph
is a quarter of the corpus; an 80K synthetic gave 0.67x), and the absolute
filtered p50 halved between runs. The exact ratio needs a quiet-machine run.
Filtered recall at 1M has NOT been measured (the bench reports unfiltered
recall only), so recall of routed queries at scale is unproven.

Write-path cost reproduced across both runs, so it is real and not noise:
build 3,834s / 4,076s (vs 1,087-1,210s), streamed inserts 67.6 / 75.0
vec/s (vs 320-441). An 80K-class synthetic shows partitioned insert at
638 vec/s vs 1,564 unpartitioned (2.4x slower); the rest of the 1M gap is
likely cache pressure and is unprofiled.

### Partitioning step 4, runs 3 and 4: filtered recall measured (SIFT-1M, ef_search=40)

First run of the filtered-recall check, back to back on the user's machine.

| | No partitioning | Partitioned |
|---|---|---|
| Filtered p50 | 8.462ms | 0.649ms |
| Unfiltered p50 | 0.553ms | 0.729ms |
| Filter tax | 15.30x | 0.89x |
| **Filtered recall@10** | **0.914** | **0.816** |
| HNSW build | 1,273s | 4,240s (3.3x) |
| Streamed inserts | 215 vec/s | 153.6 vec/s (1.4x slower) |

Reading, stated plainly: at the same nominal ef_search the partitioned
path is about 13x faster but 10 points lower in recall, so the two are not
equivalent and 0.89x vs 15.30x overstates the win. The baseline's
predicate-in-traversal search visits ~2,250 nodes per query (about 4x an
ordinary search), which acts like a much higher effective ef. The
partitioned path is an ordinary ef=40 search of a 250K-node graph, so its
recall (0.816) tracks the unfiltered global recall at ef=40 (0.798).
The fair comparison is latency at matched recall, which needs an
ef_search sweep per configuration (bench arg 8). Not yet measured at 1M.

Earlier "5x slower streamed inserts" (67.6 and 75.0 vec/s) was inflated by
a noisy machine: the quiet back-to-back run shows 1.4x. The build slowdown
is reproducible across three runs (3,834s / 4,076s / 4,240s vs 1,273s).

### Partitioning step 4, runs 5 and 6: ef_search sweep (SIFT-1M)

Filtered recall@10 (deterministic, trustworthy) at ef_search 40/100/200/400:

| | 40 | 100 | 200 | 400 |
|---|---|---|---|---|
| No partitioning | 0.914 | 0.954 | 0.969 | 0.977 |
| Partitioned (m=16, efc=64) | 0.816 | 0.882 | 0.906 | 0.913 |

Partitioned recall plateaus near 0.91; the old path at ef=40 already matches
that. Predicate-in-traversal at ef=E gathers E matches among ~4E visited
nodes, so it behaves like a much larger effective ef. Partition-graph
quality (efc=64) looks like the limiting factor, not search effort.

The sweep's LATENCY columns from this run are not usable: baseline filtered
p50 read 69/95/39/197ms (non-monotonic; the main-phase measurement of the
same index was 10.1ms), and partitioned filtered p50 at ef=40 read 2.3ms vs
0.64ms in the main phase. Causes: a loaded machine (baseline batched insert
only 6.2K vec/s, one 12s insert stall), and the sweep interleaving filtered
and unfiltered queries, which alternates between graphs and thrashes the
cache (penalising the two-graph partitioned index most). The sweep now runs
the two passes separately. Build times across partitioned runs: 3,834s /
4,076s / 4,240s / 3,325s vs 1,087-1,273s unpartitioned (2.6-3.8x).

New bench arg 9 (`m:efc`, e.g. `16:128`) sets partition sub-graph HNSW
parameters to test the graph-quality hypothesis. Not yet run at 1M.

### Partitioning step 4, run 7: partition graphs at ef_construction=200 (SIFT-1M)

Filtered recall@10 at ef_search 40/100/200: 0.834 / 0.898 / 0.921 (efc=64:
0.816 / 0.882 / 0.906), so a 3x higher ef_construction bought only about
+0.015-0.02. The graph-quality hypothesis is therefore only weakly
supported; the old path still leads (0.914 / 0.954 / 0.969). Filtered p50
from the now-separate-pass sweep: 0.927 / 1.747 / 2.500ms (monotonic, quiet
machine). Build 3,969s, streamed inserts 153.2 vec/s. At matched recall
(~0.92) that is roughly 3-4x faster than the unpartitioned filtered path
(~8.5-10ms at ef 40, recall 0.914; different sessions, approximate).
Decision: stop 1M partitioning experiments; document as a bounded opt-in.
