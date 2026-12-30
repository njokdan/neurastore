# Metadata-Partitioned Filtering — Design

Not implemented yet. This is the design worked out before writing any
code, the same discipline as everywhere else in this project: think
the tradeoffs through on paper, scope it honestly, get the hard
decisions right before they're expensive to change, and write down
what's deliberately *not* being solved as clearly as what is.

## The problem this solves, precisely

The 1M-scale investigation (`HISTORY.md`) resolved *why* moderate-
selectivity equality filters (e.g. `category = "electronics"`, ~25%
selectivity) get expensive at large scale: pushing the predicate into
HNSW graph traversal means the search needs `ef` *matching* results,
and if only 1-in-4 visited nodes match, that's structurally ~4x the
visits an equivalent unfiltered search needs. Every cheaper fix was
tested and ruled out — `ef_search` tuning (real, partial), the visit
budget, per-node hashing cost, and raising the brute-force threshold
(actively worse — 32x more raw distance computations than the graph
traversal needs). What's left needs a real structural change: stop
paying that 4x multiplier by construction, not by tuning around it.

## The core idea

For an explicitly designated field, maintain a **separate, smaller HNSW
graph per distinct value** of that field, in addition to the existing
global index. A query filtering on that field's equality searches
*only* the matching value's own graph — every node in it already
satisfies the filter, so there's no wasted exploration at all, by
construction, not by budget-tuning.

## Scope for v1 — stated explicitly, not left implicit

**In scope:**
- Exactly one partition key per collection, explicitly configured (not
  automatic, not inferred) — matches how deliberately this project has
  scoped every other feature (see `HISTORY.md`'s Phase 10 metadata
  types, which explicitly stopped at string/number/bool rather than
  arbitrary nested JSON).
- Equality filters (`FilterOp::Eq`) on the configured field only.
- Low-to-moderate cardinality fields — a hard cardinality cap, refused
  past that point (see below), not a silent memory blowup.

**Explicitly out of scope for v1, not forgotten, just not this pass:**
- Range queries (`Gt`/`Gte`/`Lt`/`Lte`) on the partition key. A
  sub-graph-per-exact-value structure doesn't help a range predicate at
  all — those keep using the existing predicate-in-traversal path,
  unchanged. Worth a completely different design (bucketed ranges, or a
  sorted structure) later, not bolted onto this one.
- Multiple simultaneous partition keys. Partitioning on two fields at
  once means a Cartesian product of sub-graphs — real complexity for a
  benefit that hasn't been proven necessary yet. One field, chosen
  explicitly, is the whole proven problem (the benchmark's `category`
  field) and the right v1 scope.
- High-cardinality fields (unique IDs, timestamps, free-text). Wrong
  tool for that job even if it were built — hundreds of thousands of
  near-empty sub-graphs would be worse than the problem being solved.

## Design

### Data structure

```rust
struct VectorIndex {
    // ... existing fields unchanged ...
    partition_key: Option<PartitionConfig>,
    partitions: FxHashMap<String, HnswIndex>,  // canonical value -> sub-graph
    unpartitioned_count: usize,                // records missing the field, see below
}

struct PartitionConfig {
    field: String,
    max_cardinality: usize,   // hard cap; refuse new values past this
}
```

`FxHashMap`, matching the reasoning already established and measured
for `metadata`/`field_index` in the 1M-scale investigation — real,
consistent per-lookup improvement, no reason to default back to std
`HashMap` for a new hot-path structure.

### Insert path

On every insert, in addition to the existing global-index insert
(unchanged):
1. If a partition key is configured and the record has that field:
   - If the value already has a sub-graph, insert into it.
   - If it's a new value and `partitions.len() < max_cardinality`,
     create a new sub-graph (own `HnswParams`, matching the global
     index's configured metric) and insert.
   - If it's a new value and the cardinality cap is already reached,
     **do not silently drop coverage** — the record still lives in the
     global index and remains fully searchable via the existing
     predicate-in-traversal path for that value. Log this once per
     newly-refused value (not per insert), so a cardinality
     misconfiguration is visible, not a silent, slow degradation
     nobody notices until they ask why a specific value stayed slow.
2. If the record doesn't have the partition field at all, it lives in
   the global index only — the existing behavior, unchanged.

**A real, honest cost stated plainly, not glossed over**: a partitioned
record's vector and graph metadata now exist in two places (global
index + its partition). That's a real, roughly-2x memory cost for
partitioned records specifically — the entire reason this stays opt-in
and single-field rather than automatic.

### Query path

`search_filtered` with an `Eq` op on the configured partition field:
route directly to that value's sub-graph (or, if the value has no
sub-graph — never inserted, or cardinality-capped — fall through to the
existing global-index behavior, correctness preserved either way).
Every other case (unfiltered, `Eq` on a non-partitioned field, any
range op, any field beyond the cardinality cap) uses the existing path,
completely unchanged.

### Delete / update path

Tombstone in both the global index and the record's partition sub-graph
(if it has one) — mirrors how updates already work today (a new
internal node id, old one tombstoned, not modified in place).

### Compaction

`Engine::compact()` currently rebuilds one index using previously-used
`HnswParams` (`compact_rebuilds_index_when_one_exists_using_previously_used_params`,
an existing, real, tested guarantee). With partitioning, compaction
needs to rebuild the global index *and* every partition sub-graph the
same way — same params-reuse guarantee, just applied N+1 times instead
of once. A real, mechanical extension of existing, working logic, not
a new concept.

### HTTP API / client / CLI

**Deliberately not touched in this design pass.** Configuring a
partition key is a real, consequential, hard-to-reverse decision (it
changes memory footprint and insert cost) — exposing it broadly before
the core mechanism is built and proven correct would repeat the exact
mistake this project has avoided everywhere else (`#[serde(untagged)]`
against bincode in Phase 10, the metadata-partitioned architecture
itself only being pursued after cheaper fixes were ruled out). Land it
as an internal, `VectorIndex`/`Engine`-level capability first, prove it
with real tests and a real 1M-scale benchmark, *then* decide the right
shape for the public API.

## What "done" looks like for a first implementation pass

1. ✅ **Complete.** `PartitionConfig`, `Partition` (a minimal
   `{ hnsw, tombstoned }` wrapper -- deliberately not a full second
   `VectorIndex`, since a partition needs no `field_index` or per-record
   metadata storage of its own), and `partitions: FxHashMap<...>` on
   `VectorIndex`, wired through `insert`/`delete`/`build` (and therefore
   `compact`, which is just a `scan_live()` + `build()` under the hood
   -- no separate compaction-specific partition logic needed at all).
   `Engine::set_partition_key()` added, tracked the same way
   `index_params` already is, so `compact()` doesn't silently drop
   partitioning on rebuild -- proven by a dedicated test, not assumed
   because the mechanism looks similar. 8 new tests (7 in
   `vector_index.rs`, 1 at the `Engine` level), 149 Rust tests total,
   zero behavior change for the 89 pre-existing tests (all pass
   unchanged with `partition_key: None`). `build()`/`empty()`'s
   signatures changed (new `Option<PartitionConfig>` parameter) -- the
   one external call site (`engine.rs`) was the only thing to update,
   confirmed before making the change, not discovered after.
2. ✅ **Complete.** Query routing for the equality-on-partition-key case.
   `Partition` gained an `id_map`; `search_filtered_with_max_visits_and_threshold`
   and `search_filtered_with_stats` route an `Eq` filter on the configured
   field to that value's sub-graph (tombstones overfetched past, as in the
   global `search`). Candidate sets at or under the brute-force threshold
   still use exact brute force, which is faster and exact; routing applies
   only where the old path would have started predicate-in-traversal.
   Range ops, other fields, cap-refused values and partitioning-off all
   fall through unchanged. 6 new tests (routing isolation, recall vs exact,
   delete/move exclusion, fallthrough cases, cap fallback, off-unchanged);
   103 lib + 52 server = 155 Rust tests passing. **Not yet measured at
   scale** -- that is step 4.
3. Real tests: partition isolation (a value's sub-graph never returns
   another value's records — the same property already proven for
   collections in Phase 8), cardinality-cap refusal behavior, fallback
   correctness when a value has no sub-graph, compaction correctness
   for N+1 indexes, and a recall/correctness comparison against the
   existing brute-force ground truth helper already used throughout
   this codebase. **Isolation, cardinality-cap refusal, delete/update
   tombstoning, and rebuild correctness done as part of step 1 above.**
   The recall/correctness comparison against brute-force ground truth
   is step 2's job, once there's a partition-aware query path to
   compare.
4. A real benchmark comparison at the same 1M/25%-selectivity scale
   that produced every number in this investigation — the only number
   that actually matters: does the filter tax approach the 10K-scale
   headline number (1.13–1.32x) now that filtered queries never
   explore non-matching regions of the graph at all. **Done, with a bounded result** (see PORTFOLIO.md): about 3-4x lower filtered latency at matched recall near 0.92, but recall plateaus at about 0.92-0.93 and build time is about 3x. Kept as an opt-in feature; not pursued further at 1M scale.

## Honest expectation, not a promise

The reasoning is sound and the isolation property (a sub-graph contains
only matching records) directly eliminates the exact cost the
investigation measured. But every other fix in this investigation that
looked reasoned through on paper got a real number before being
trusted — this gets the same treatment. If the real 1M-scale number
doesn't land near the headline target, that's the next honest finding,
not a reason to have skipped the test.
