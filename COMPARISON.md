# NeuraStore vs. pgvector vs. Milvus

A honest, fairly-measured comparison — every number below was measured
client-to-server (not an in-process shortcut), on the same siftsmall
corpus, using the same warm-up and randomized-order methodology across
all three engines. Where a number changed after further investigation,
that investigation is described rather than hidden. See `bench/README.md`
for exact reproduction steps and raw data.

## The numbers

| Metric | pgvector | Milvus | NeuraStore |
|---|---|---|---|
| Recall@10 | 0.984 | 0.988 | 0.983 |
| Insert throughput (vec/sec) | 1,633 | 2,545 | **15,649–17,927** |
| Unfiltered query p50 | 2.81ms | 5.99ms | **2.04–2.81ms** |
| Filtered query p50 (25% selectivity) | 7.23ms | 6.41ms | **2.69–3.18ms** |
| Filter tax (filtered/unfiltered ratio) | 2.6x | 1.1x | **1.13–1.32x** |

All NeuraStore ranges reflect real run-to-run variance across multiple
measurements, reported honestly rather than cherry-picking the best run.

## What this means

**Recall**: a three-way tie. NeuraStore's from-scratch HNSW implementation
finds true nearest neighbors at essentially the same rate as two mature,
widely-used production systems.

**Insert throughput**: NeuraStore's HTTP API inserts roughly 9-11x faster
than pgvector and 6-7x faster than Milvus. This number has an unusually
well-documented history — an early measurement (824 vec/sec) looked like
a real deficit and drove real engineering work (a binary bulk-insert
protocol) before further testing revealed the actual cause was a test
harness bug, not an engine limitation. See "How this was measured"
below for the full story; it's a better example of how this project's
numbers were arrived at than the final figure alone would suggest.

**Unfiltered latency**: ties or beats pgvector, clearly beats Milvus.

**Filtered latency and filter tax**: this is the number the whole
project was built around. pgvector pays a real, measured 2.6x latency
tax the moment a structured filter is added to a vector query — the
classic overfetch-then-discard pattern. Milvus does much better (1.1x).
NeuraStore's filter is pushed directly into the HNSW graph traversal
instead of applied after fetching an unfiltered result set, and beats
pgvector's tax at every tested selectivity while coming close to or
matching Milvus's near-parity number.

## What's not in this table, and why

**No head-to-head "NeuraStore wins overall" claim.** It doesn't, and
framing it that way would misrepresent both sides. pgvector and Milvus
have years of production hardening, client libraries in every major
language, managed hosting options, and large user communities —
structural advantages a project this young cannot claim and shouldn't
pretend to. This table compares one thing precisely: core engine
performance on a fixed workload, measured fairly. It says nothing about
operational maturity, ecosystem, or production readiness.

**No gRPC/binary protocol comparison for Milvus specifically.**
NeuraStore's HTTP/JSON API was benchmarked against Milvus's own gRPC
client, which is a real, unavoidable asymmetry (different wire
protocols) rather than something either side did wrong.

## How this was measured

1. **Baseline (pgvector, Milvus)**: `bench/scripts/bench_pgvector.py`,
   `bench_milvus.py` — Docker Compose, official client libraries, warm-up
   pass before timing, randomized filtered/unfiltered order to rule out
   ordering bias.
2. **NeuraStore, fair comparison**: `bench/scripts/bench_neurastore_http.py`
   — same dataset, same methodology, against a real running
   `cargo run --release --bin server` instance over actual HTTP.
3. **Insert throughput specifically** required an extra round of
   investigation. A `clean_insert_benchmark.sh` script now runs each
   condition against a genuinely fresh server process and empty data
   directory — the fix for a subtle bug where a reused server process
   was silently measuring index-update cost (from a prior run's
   already-built index) instead of a true fresh bulk load.

Every number in the table above reflects the corrected methodology.

## At 1M scale — a real, unresolved finding, not yet folded into the headline table above

Every number above was measured at ~10K records (siftsmall). Tested
once at real 1M scale (texmex SIFT-1M, real embeddings, in-process —
not yet re-run over HTTP at this scale) via
`cargo run --release --bin bench_neurastore -- bench/data/sift 10 40`:

| Metric | 10K scale | 1M (ef_search=40) | 1M (ef_search=200) | 1M (+max_visits=100K) | 1M (+FxHashMap fix) | 1M (brute force, threshold=300K) |
|---|---|---|---|---|---|---|
| Recall@10 | 0.983 | 0.825 | 0.941 | 0.941 | 0.941 | n/a (brute force is exact) |
| Filter tax | 1.13–1.32x | 12.62x | 6.59x | 7.22x (worse) | 6.68x (unchanged) | 14.21x (worse still) |

**Resolved, decisively**: profiling instrumentation measured the real
cause at 1M scale — hit rate (nodes matched / nodes visited during
filtered traversal) landed at 25.0%, essentially exact against the
~25% base filter selectivity, with zero of 10,000 queries anywhere near
exhausting their visit budget. This rules out a graph connectivity
defect — the traversal genuinely needs ~4x the visits an equivalent
unfiltered search would, because only 1-in-4 visited nodes match.
Forcing the existing brute-force path at real scale (250,000
candidates) was tested as a cheaper alternative to a new architecture
and made things clearly worse — brute force means ~32 million distance
computations per query at that scale, over 32x the graph traversal's
~7,800. Every cheap hypothesis is now exhausted; a real
metadata-partitioned filtering architecture is the well-justified next
direction. Full reasoning in `PORTFOLIO.md`.


## Beyond the benchmark: what the numbers above do not cover

Checked December 2026 against each vendor's own docs. Pricing and
features change; re-verify before quoting. None of this is measured by
NeuraStore's benchmarks.

### Maturity, ecosystem, hosting (pgvector, Milvus)

pgvector and Milvus have years of production use, clients in every major
language, managed hosting and large communities. NeuraStore has one
author, a Python client, no managed offering, no replication or
sharding, and no production deployments. That gap is structural and not
closed by performance work.

### Pinecone (managed, closed source)

| | Pinecone | NeuraStore |
|---|---|---|
| Model | Managed serverless only (bring-your-own-cloud on request) | Self-hosted, open source (Apache 2.0) |
| Cost | Free Starter (2 GB); Builder $20/mo; Standard $50/mo minimum then storage $0.33/GB/mo, reads $16-18 per million units, writes $4-4.50 per million | Your own compute |
| Reads billed | 1 read unit per GB of the searched namespace, minimum 0.25 per query | n/a |
| Filtering | Metadata filtering, published research on accurate filtered search | Filter in graph traversal; partitioning in progress |
| Measured here | No. No Pinecone benchmark was run. | Yes |

Read units scale with namespace size, so cost per query grows with the
data searched. NeuraStore's advantage is cost control and self-hosting,
not a measured speed win. Source: pinecone.io/pricing.

### LanceDB (closest technical competitor)

Rust-native, embedded or cloud, and in the same niche. Its documented
default is pre-filtering: eligible rows are limited before candidate
selection, so a filtered query returns the true nearest matching rows.
It recommends scalar indexes on filtered columns and, for few matches,
exact search over eligible rows (`bypass_vector_index`), the same idea as
NeuraStore's brute-force path. Post-filtering is available and can
return fewer than `limit` rows. LanceDB's own docs warn that approximate
search can miss qualifying neighbors. No like-for-like SIFT-1M filtered
benchmark exists between the two; running one is a pending task.
Source: docs.lancedb.com/search/filtering.

### Agent-memory layer (Mem0, Zep, Letta)

These sit above a vector store and are not direct database competitors.

| | What it is | License |
|---|---|---|
| Mem0 | Memory CRUD API over a backing vector store (Qdrant, Chroma, pgvector); hosted tier roughly $19-249/mo | Apache 2.0 |
| Zep (Graphiti) | Temporal knowledge graph needing a graph DB plus vector search | Apache 2.0 |
| Letta (MemGPT) | Stateful agent runtime with tiered core and archival memory | Apache 2.0 |

Published comparisons give no independent retrieval benchmarks for the
three; Zep's "sub-200ms graph queries" is a vendor claim. Their
backends are potential integration targets for NeuraStore rather than
rivals. A positioning claim of "sub-10ms agent memory" is not yet true
for filtered queries at 1M scale and should wait for the partitioning
result. Source: dev.to comparison, retrieved Dec 2026 (secondary source).

### 1M scale with metadata partitioning enabled (NeuraStore only)

Same SIFT-1M run, partitioning on the `category` field, filtered recall
measured against exact ground truth on 200 sampled queries. Latency from
the quiet-machine sweep; build time is of the 800K batch build.

| | No partitioning | Partitioned (m=16, efc=200) |
|---|---|---|
| Filtered recall@10, ef_search 40 / 100 / 200 | 0.914 / 0.954 / 0.969 | 0.834 / 0.898 / 0.921 |
| Filtered p50 (ms), ef_search 40 / 100 / 200 | ~8.5-10 at ef 40 (see note) | 0.93 / 1.75 / 2.50 |
| Filter tax at ef_search 40 | 15.3-15.6x | 0.89-0.99x |
| HNSW build (800K) | 1,087-1,273s | 3,325-4,240s |

Note: the unpartitioned latency at ef 100/200 was not measured cleanly
(the sweep ran on a loaded machine), so no matched-recall speedup is
quoted beyond roughly 3-4x at recall ~0.92. Partitioned recall plateaus
near 0.91-0.93; the unpartitioned path reaches 0.977 at ef_search 400.
Not compared against pgvector or Milvus at this scale.

### Qdrant (closest Rust competitor, added 30 Dec 2026)

Open source, Rust, widely used. Figures below are Qdrant's own
measurements (1M deep-image-96 vectors, v1.18.2, one laptop-class
machine) and are not comparable to NeuraStore's SIFT-1M runs. None of
this was measured by NeuraStore's benchmarks.

| | Qdrant (its own numbers) | NeuraStore |
|---|---|---|
| Filtered recall, 20% filter | 94.8% at 1.2 ms (filterable HNSW) | about 0.92 at 25%, partitioned, ef 200 |
| Filtered recall, 1% filter | 99.8% at 1.0 ms (filterable HNSW) | not measured below 25% |
| ACORN cost | about 2.1-2.9x latency on single filters | n/a |
| Filterable-HNSW build cost | 4.4-5.6x longer | 2.6-3.8x longer (partitioned) |
| Hybrid (BM25 + sparse + dense), multivectors | Yes | No |
| RBAC, audit log, backups and restore, rolling upgrades | Yes | Auth, TLS and rate limiting only |
| Embedded edge option | Qdrant Edge (beta) | No |

Qdrant's recall on filtered queries is higher than NeuraStore's
partitioning plateau, and its feature set is wider. Sources:
qdrant.tech/blog/filtered-vector-search-acorn and qdrant.tech.

## Where NeuraStore is distinct, and where it is not

Honest status: today NeuraStore has no capability a competitor lacks.
Its differences are in posture and method, and the rest must be earned.

Distinct today:
- Every claim is backed by a measurement against exact ground truth,
  and failed hypotheses are published (HISTORY.md), not removed.
- The benchmark reports filtered recall and the filter tax together, so
  a speed gain cannot hide a recall loss.
- A small, from-scratch Rust codebase that one person can read end to end.

Not distinct: HNSW, filtered traversal, partitioning and brute-force
fallback all exist elsewhere. The engine is not faster or more complete
than Qdrant, Milvus or pgvector overall.

To be earned (roadmap phase 13): a planner that picks the plan from
estimated selectivity, a per-collection recall target, a sampled exact
audit and tail-recall reporting. The position this supports is
"measured recall, not claimed recall". It is a claim only after the
phase-13 pass test holds on real data.
