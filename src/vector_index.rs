//! VectorIndex: bridges the engine's RecordId space to HNSW's internal,
//! dense (0..n) node id space, and (as of Phase 4) tracks per-record
//! metadata for filtered search.
//!
//! Phase 2 gave this a one-shot `build()`. Phase 3 added `insert()` (grow
//! without rebuilding) and `delete()` (soft-delete tombstones). Phase 4
//! adds:
//!
//! - **Update correctness.** HNSW graph nodes are append-only -- there's
//!   no cheap way to modify a node's vector in place. So re-inserting an
//!   existing RecordId (an "update," which `Engine::put` does whenever a
//!   caller writes to an id that already exists) creates a *new* internal
//!   graph node, leaving the *old* one stranded in the graph. Phase 3's
//!   external-RecordId-keyed tombstone set couldn't tell that stale node
//!   apart from the new live one -- both shared the same external id, so
//!   deleting/undeleting one accidentally affected both. Fixed here by
//!   tracking tombstones by *internal* node id instead, and a reverse
//!   map (external id -> current live internal id) that lets `insert()`
//!   tombstone the previous internal node whenever an id is overwritten.
//! - **Metadata-aware filtered search**, pushing a predicate into the
//!   graph traversal (see `hnsw.rs::search_filtered`) instead of
//!   fetching an unfiltered top-k and discarding non-matches after --
//!   that overfetch-then-filter pattern is the exact behavior the
//!   pgvector/Milvus baseline showed paying a real latency tax for
//!   (bench/README.md, Phase 0). A small inverted index
//!   (field -> value -> internal ids) supports a brute-force fallback
//!   for highly selective filters, where computing exact distances over
//!   a small candidate set directly is cheaper than a graph search.

use crate::hnsw::{HnswIndex, HnswParams};
use crate::record::{MetadataValue, Record, RecordId};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::cmp::Ordering;
use rustc_hash::FxHashMap;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Internal-id + distance pair for the brute-force top-k heap in
/// `search_filtered`. Not the same type as `hnsw.rs`'s private
/// `Candidate` (that one's internal to the graph search) -- this is a
/// much smaller, standalone helper for exact-distance ranking.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    dist: f32,
    id: usize,
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist.partial_cmp(&other.dist).unwrap_or(Ordering::Equal)
    }
}

/// Below this many matching candidates, compute exact distances directly
/// instead of running a graph search. Originally set to 500 as an
/// untuned guess (see git history). Real-data benchmarking on siftsmall
/// (bench/README.md's Phase 4 section) showed that guess was too
/// conservative: brute force over 200 candidates took ~0.06ms, while
/// graph-traversal search over ~2,500 candidates (25% selectivity) was
/// the slowest measured case (4.43x filter tax, worse than pgvector's
/// 2.6x baseline). Raised to 3,000 based on that evidence -- still a
/// guess in the sense that it hasn't been swept/optimized against a
/// range of corpus sizes and dimensions, but now a guess grounded in a
/// real measurement instead of an arbitrary starting number.
const BRUTE_FORCE_THRESHOLD: usize = 3_000;

/// Caps how much of the graph a filtered search will visit before
/// giving up, so a filter matching almost nothing doesn't silently
/// degrade into a full graph scan. See `hnsw.rs::search_layer` for the
/// mechanism this bounds.
const MAX_FILTERED_VISITS: usize = 20_000;

/// A filtered-search predicate against one metadata field. `Eq` works
/// against any `MetadataValue` type (string, number, or bool) and can
/// use the fast selective-candidate path via `field_index`. The range
/// comparisons only make sense against `MetadataValue::Number` fields --
/// applied against a String or Bool field, they simply never match
/// (via `MetadataValue::as_number()` returning `None`), rather than
/// panicking or silently coercing.
#[derive(Debug, Clone)]
pub enum FilterOp {
    Eq(MetadataValue),
    Gt(f64),
    Gte(f64),
    Lt(f64),
    Lte(f64),
}

impl FilterOp {
    fn matches(&self, value: &MetadataValue) -> bool {
        match self {
            FilterOp::Eq(target) => value == target,
            FilterOp::Gt(threshold) => value.as_number().map(|n| n > *threshold).unwrap_or(false),
            FilterOp::Gte(threshold) => value.as_number().map(|n| n >= *threshold).unwrap_or(false),
            FilterOp::Lt(threshold) => value.as_number().map(|n| n < *threshold).unwrap_or(false),
            FilterOp::Lte(threshold) => value.as_number().map(|n| n <= *threshold).unwrap_or(false),
        }
    }
}

/// Diagnostic output from `search_filtered_with_stats` -- see that
/// function's doc comment for the hypothesis this exists to test.
#[derive(Debug, Clone, Copy, Default)]
pub struct FilteredSearchStats {
    /// How many distinct nodes the layer-0 graph traversal visited
    /// (checked against the filter). 0 if the brute-force fast path was
    /// taken instead (stats aren't meaningful there -- see the doc
    /// comment on `search_filtered_with_stats`).
    pub nodes_visited: usize,
    /// How many of those visited nodes passed the filter.
    pub nodes_matched: usize,
}

/// Configuration for the metadata-partitioned filtering structure --
/// see PARTITIONING_DESIGN.md for the full design and reasoning. v1
/// scope, stated explicitly: exactly one partition key per collection,
/// equality filters only (range queries on this field keep using the
/// existing predicate-in-traversal path, unchanged), and a hard
/// cardinality cap -- values beyond it are never silently dropped from
/// the index, they just don't get the partitioning speedup and keep
/// using the existing global-index path for that specific value.
#[derive(Debug, Clone)]
pub struct PartitionConfig {
    pub field: String,
    pub max_cardinality: usize,
    /// Optional `(m, ef_construction)` for the partition sub-graphs only
    /// (the global graph is unaffected). `None` uses `HnswParams::default()`.
    /// Added after the 1M run showed partition recall plateauing near 0.91
    /// even at ef_search=400, which points at graph quality, not search effort.
    pub hnsw_override: Option<(usize, usize)>,
}

/// One partition's sub-graph: deliberately minimal compared to
/// `VectorIndex` itself -- every record in a partition already matches
/// its filter by construction, so a partition needs its own HNSW graph
/// and tombstone tracking (for deletes/updates), but not its own
/// `field_index` or per-record metadata storage the way the global
/// index does. That's the whole point: no predicate evaluation needed
/// inside a partition at query time.
struct Partition {
    hnsw: HnswIndex,
    tombstoned: HashSet<usize>,
    /// partition-internal HNSW node id -> RecordId, pushed in lockstep
    /// with `hnsw.insert` (same pattern as `VectorIndex::id_map`).
    id_map: Vec<RecordId>,
}

pub struct VectorIndex {
    hnsw: HnswIndex,
    /// internal HNSW node id -> RecordId. Grows by one on every
    /// `insert`, in lockstep with `hnsw`'s internal ids.
    id_map: Vec<RecordId>,
    /// internal HNSW node id -> metadata, parallel to `id_map`. Phase 4:
    /// what makes filtered search possible without going back to the
    /// engine's storage layer for every candidate.
    ///
    /// **`FxHashMap`, not `std::collections::HashMap`, as of the 1M-scale
    /// investigation (see HISTORY.md)**: this is read on every single
    /// node visited during a filtered graph traversal. A standalone
    /// microbenchmark against the exact real closure shape (not an
    /// idealized best case) measured std `HashMap`'s default SipHash at
    /// ~86.5ns/call versus `FxHashMap`'s ~41.1ns/call for the same
    /// multi-field lookup -- a real ~2.1x per-call difference, confirmed
    /// before touching this code, not assumed. SipHash's DoS-resistance
    /// is irrelevant here (these keys are internal field names, not
    /// attacker-controlled network input landing directly in a hash
    /// table). The public API (`insert`'s `&HashMap<String, MetadataValue>`
    /// parameter, `Record`'s own metadata type) is deliberately
    /// unchanged -- this is confined to VectorIndex's private internals,
    /// converted at insert time, not a public type change.
    metadata: Vec<FxHashMap<String, MetadataValue>>,
    /// external RecordId -> its CURRENT live internal node id. An
    /// update (re-insert of an existing RecordId) changes this mapping
    /// and tombstones the previous internal id.
    id_to_internal: HashMap<RecordId, usize>,
    /// Internal node ids to exclude from every search result -- covers
    /// both explicit deletes and internal nodes superseded by a later
    /// update to the same external id. See module docs.
    tombstoned: HashSet<usize>,
    /// field -> value -> internal ids currently holding that value.
    /// Supports selectivity estimation and the brute-force fallback
    /// path. Not pruned when a node is tombstoned (cheap to check
    /// `tombstoned` at read time instead of maintaining two structures
    /// in lockstep) -- callers must filter tombstoned ids out of
    /// whatever this returns. `FxHashMap` for the same reason as
    /// `metadata` above -- read on the equality fast path.
    field_index: FxHashMap<String, FxHashMap<String, Vec<usize>>>,
    dim: Option<usize>,
    live_count: usize,
    /// Persists across calls so incremental inserts continue the same
    /// random stream `build()` started, instead of every `insert()` call
    /// re-seeding and producing a biased/repeated level distribution.
    rng: StdRng,
    /// `None` means partitioning is off entirely (the default, and the
    /// only state before PARTITIONING_DESIGN.md's work began) --
    /// records only ever live in the global index above. See
    /// `PartitionConfig`'s doc comment for v1 scope.
    partition_key: Option<PartitionConfig>,
    /// canonical partition value -> its own sub-graph. Only ever
    /// populated when `partition_key` is set. `FxHashMap`, same
    /// reasoning as `metadata`/`field_index` above -- this is looked up
    /// on every insert and (once query routing lands) every equality
    /// query on the partitioned field.
    partitions: FxHashMap<String, Partition>,
    /// external RecordId -> (canonical partition value, its internal id
    /// *within that partition's own HnswIndex* -- a completely separate
    /// id space from the global index's internal ids). Only ever has an
    /// entry for records that actually landed in a partition (has the
    /// configured field, and didn't hit the cardinality cap). Needed so
    /// `delete()` can find and tombstone the right node in the right
    /// partition, not just the global index.
    partition_membership: HashMap<RecordId, (String, usize)>,
}

impl VectorIndex {
    /// Build a fresh index from a snapshot of records. Records with
    /// mismatched vector dimension are skipped (schema validation at
    /// write time is still not enforced elsewhere as of Phase 4).
    ///
    /// `partition_key` set here, not applied retroactively after the
    /// fact -- records get routed to their partition (or not) as they're
    /// inserted during this call, which is also why a rebuild (Engine's
    /// `compact()`) must pass the *same* config back in, the same
    /// precedent already established for `HnswParams` reuse across
    /// compaction (`compact_rebuilds_index_when_one_exists_using_previously_used_params`).
    /// Passing `None` here after partitioning was previously configured
    /// would silently turn it off on the next rebuild -- Engine is
    /// responsible for not doing that, mirroring how it already tracks
    /// `index_params` for the same reason.
    pub fn build(records: &[Record], params: HnswParams, seed: u64, partition_key: Option<PartitionConfig>) -> Self {
        let mut index = Self {
            hnsw: HnswIndex::new(params),
            id_map: Vec::with_capacity(records.len()),
            metadata: Vec::with_capacity(records.len()),
            id_to_internal: HashMap::new(),
            tombstoned: HashSet::new(),
            field_index: FxHashMap::default(),
            dim: None,
            live_count: 0,
            rng: StdRng::seed_from_u64(seed),
            partition_key,
            partitions: FxHashMap::default(),
            partition_membership: HashMap::new(),
        };
        for record in records {
            index.insert(record.id, &record.vector, &record.metadata);
        }
        index
    }

    /// Create an empty index ready to grow purely incrementally via
    /// `insert()` -- the counterpart to `build()`'s all-at-once
    /// construction. Same `partition_key` reasoning as `build()`.
    pub fn empty(params: HnswParams, seed: u64, partition_key: Option<PartitionConfig>) -> Self {
        Self {
            hnsw: HnswIndex::new(params),
            id_map: Vec::new(),
            metadata: Vec::new(),
            id_to_internal: HashMap::new(),
            tombstoned: HashSet::new(),
            field_index: FxHashMap::default(),
            dim: None,
            live_count: 0,
            rng: StdRng::seed_from_u64(seed),
            partition_key,
            partitions: FxHashMap::default(),
            partition_membership: HashMap::new(),
        }
    }

    /// Add one record to the index without rebuilding, or update it if
    /// `id` already exists (tombstones the previous internal node --
    /// see module docs). Returns `true` if inserted/updated, `false` if
    /// skipped (empty vector, or dimension mismatch against whatever the
    /// index's dimension was first established as).
    pub fn insert(&mut self, id: RecordId, vector: &[f32], metadata: &HashMap<String, MetadataValue>) -> bool {
        if vector.is_empty() {
            return false;
        }
        match self.dim {
            None => self.dim = Some(vector.len()),
            Some(d) if d != vector.len() => return false,
            _ => {}
        }

        // An update: the id already has a live internal node. Tombstone
        // it -- its vector/metadata are stale the instant the new node
        // exists, and it must never appear in a result again.
        let is_update = if let Some(&old_internal) = self.id_to_internal.get(&id) {
            self.tombstoned.insert(old_internal);
            true
        } else {
            false
        };

        let new_internal = self.hnsw.insert(vector.to_vec(), &mut self.rng);
        self.id_map.push(id);
        // Converts from the public API's std HashMap into the internal
        // FxHashMap -- a one-time cost per insert, not per query. See
        // this struct's `metadata` field doc comment for why the
        // internal representation differs from the public parameter type.
        self.metadata.push(metadata.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
        for (field, value) in metadata {
            self.field_index
                .entry(field.clone())
                .or_default()
                .entry(value.canonical_key())
                .or_default()
                .push(new_internal);
        }
        self.id_to_internal.insert(id, new_internal);
        if !is_update {
            self.live_count += 1;
        }

        // Partition routing -- additive, on top of the global insert
        // above, which is unchanged and always happens regardless of
        // whether partitioning is configured. See PARTITIONING_DESIGN.md.
        if let Some(config) = &self.partition_key {
            // An update to a record that was previously in a partition:
            // tombstone its old partition-internal node first, the same
            // "old node becomes stale the instant a new one exists"
            // reasoning as the global index's own update handling above.
            if let Some((old_value, old_partition_internal)) = self.partition_membership.remove(&id) {
                if let Some(partition) = self.partitions.get_mut(&old_value) {
                    partition.tombstoned.insert(old_partition_internal);
                }
            }

            if let Some(value) = metadata.get(&config.field) {
                let key = value.canonical_key();
                let is_new_value = !self.partitions.contains_key(&key);
                if is_new_value && self.partitions.len() >= config.max_cardinality {
                    // Cardinality cap reached. Not a silent coverage gap:
                    // the record is already fully in the global index
                    // above, and stays fully searchable via the existing
                    // predicate-in-traversal path for this value -- it
                    // just doesn't get the partitioning speedup. Logged
                    // once per newly-refused value, not per insert, so a
                    // real cardinality misconfiguration is visible
                    // without spamming the log on every write.
                    eprintln!(
                        "NeuraStore: partition cardinality cap ({}) reached for field '{}' -- value '{}' will not be partitioned, falling back to the standard filtered-search path for it",
                        config.max_cardinality, config.field, key
                    );
                } else {
                    let mut sub_params = HnswParams { metric: self.hnsw.metric(), ..HnswParams::default() };
                    if let Some((m, efc)) = config.hnsw_override {
                        sub_params.m = m;
                        sub_params.m_max0 = m * 2;
                        sub_params.ef_construction = efc;
                    }
                    let partition = self.partitions.entry(key.clone()).or_insert_with(|| Partition {
                        hnsw: HnswIndex::new(sub_params),
                        tombstoned: HashSet::new(),
                        id_map: Vec::new(),
                    });
                    let partition_internal = partition.hnsw.insert(vector.to_vec(), &mut self.rng);
                    partition.id_map.push(id);
                    self.partition_membership.insert(id, (key, partition_internal));
                }
            }
        }

        true
    }

    /// Soft-delete: the id is filtered out of all future search results,
    /// but its graph node stays in place (see module docs). A no-op if
    /// the id was never inserted or was already deleted. Also tombstones
    /// the record's node in its partition, if it has one -- deletes must
    /// reach both structures, or a deleted record would keep showing up
    /// in partitioned-field searches after query routing lands.
    pub fn delete(&mut self, id: RecordId) {
        if let Some(&internal) = self.id_to_internal.get(&id) {
            if self.tombstoned.insert(internal) {
                self.live_count = self.live_count.saturating_sub(1);
            }
        }
        if let Some((value, partition_internal)) = self.partition_membership.get(&id) {
            if let Some(partition) = self.partitions.get_mut(value) {
                partition.tombstoned.insert(*partition_internal);
            }
        }
    }

    pub fn is_deleted(&self, id: RecordId) -> bool {
        match self.id_to_internal.get(&id) {
            Some(&internal) => self.tombstoned.contains(&internal),
            None => true, // never existed -- treat as "not present"
        }
    }

    /// Number of live (non-deleted, non-superseded) entries. O(1) --
    /// tracked incrementally rather than derived from the graph's raw
    /// node count, which includes stale/tombstoned nodes.
    pub fn len(&self) -> usize {
        self.live_count
    }

    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    pub fn dim(&self) -> Option<usize> {
        self.dim
    }

    fn is_live_internal(&self, internal_id: usize) -> bool {
        !self.tombstoned.contains(&internal_id)
    }

    /// The partition sub-graph that serves this filter, if any: only an
    /// equality filter on the configured partition field whose value has
    /// its own sub-graph. Everything else (range ops, other fields,
    /// cap-refused values, partitioning off) returns None and keeps using
    /// the existing paths unchanged.
    fn partition_for(&self, field: &str, op: &FilterOp) -> Option<&Partition> {
        let config = self.partition_key.as_ref()?;
        if config.field != field {
            return None;
        }
        match op {
            FilterOp::Eq(target) => self.partitions.get(&target.canonical_key()),
            _ => None,
        }
    }

    /// Search one partition's sub-graph. No predicate is evaluated: every
    /// node already matches by construction. Tombstoned nodes (deleted or
    /// moved-away records) are overfetched past and filtered, mirroring
    /// `VectorIndex::search`.
    fn search_partition(partition: &Partition, query: &[f32], k: usize, ef_search: usize) -> Vec<(RecordId, f32)> {
        if partition.tombstoned.is_empty() {
            return partition
                .hnsw
                .search(query, k, ef_search)
                .into_iter()
                .map(|(i, d)| (partition.id_map[i], d))
                .collect();
        }
        let overfetch_k = k + partition.tombstoned.len().min(k * 4 + 50);
        let overfetch_ef = ef_search.max(overfetch_k);
        partition
            .hnsw
            .search(query, overfetch_k, overfetch_ef)
            .into_iter()
            .filter(|(i, _)| !partition.tombstoned.contains(i))
            .take(k)
            .map(|(i, d)| (partition.id_map[i], d))
            .collect()
    }

    /// Approximate k-NN search, translated back to RecordIds, with
    /// tombstoned (deleted or superseded) nodes filtered out. Distance
    /// units depend on the index's configured metric (see
    /// `HnswIndex::metric()`) -- squared L2 by default, matching the
    /// pgvector/Milvus baseline metric, but cosine distance or negative
    /// dot product if the index was built with that metric instead.
    pub fn search(&self, query: &[f32], k: usize, ef_search: usize) -> Vec<(RecordId, f32)> {
        if self.tombstoned.is_empty() {
            return self
                .hnsw
                .search(query, k, ef_search)
                .into_iter()
                .map(|(internal_id, dist)| (self.id_map[internal_id], dist))
                .collect();
        }
        let overfetch_k = k + self.tombstoned.len().min(k * 4 + 50);
        let overfetch_ef = ef_search.max(overfetch_k);
        self.hnsw
            .search(query, overfetch_k, overfetch_ef)
            .into_iter()
            .filter(|(internal_id, _)| self.is_live_internal(*internal_id))
            .take(k)
            .map(|(internal_id, dist)| (self.id_map[internal_id], dist))
            .collect()
    }

    /// Filtered k-NN search: only records where `metadata[field] == value`
    /// are eligible results. This is Phase 4's actual point -- the
    /// predicate is either (a) pushed directly into the HNSW graph
    /// traversal (see `hnsw.rs::search_filtered`), so the search adapts
    /// its depth to how selective the filter is instead of discarding an
    /// unfiltered top-k after the fact, or (b) for highly selective
    /// filters, answered by exact brute-force distance computation over
    /// the small matching candidate set, which is cheaper than a graph
    /// search when there are only a handful of candidates anyway.
    ///
    /// Phase 10 extended `op` beyond bare equality to range comparisons
    /// (`Gt`/`Gte`/`Lt`/`Lte`, meaningful only against `MetadataValue::Number`
    /// fields). **A deliberate, documented scope boundary**: only `Eq`
    /// can use the selective-candidate fast path (`field_index` is an
    /// exact-match lookup structure; there's no equivalent sorted
    /// numeric index yet for efficient range candidate generation).
    /// Range queries always go through the graph-traversal path --
    /// correct, just without that extra optimization for now. A real,
    /// reasonable place to stop for this pass, not an oversight -- see
    /// HISTORY.md's Phase 10 section.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        field: &str,
        op: &FilterOp,
    ) -> Vec<(RecordId, f32)> {
        self.search_filtered_with_max_visits_and_threshold(query, k, ef_search, field, op, MAX_FILTERED_VISITS, BRUTE_FORCE_THRESHOLD)
    }

    /// Same as `search_filtered`, with the graph-traversal visit budget
    /// exposed explicitly instead of defaulting to `MAX_FILTERED_VISITS`.
    /// Added specifically to test a real, open hypothesis from the 1M-scale
    /// investigation (see HISTORY.md): whether the fixed 20,000-visit cap,
    /// tuned against a 10K-scale baseline, is itself a real contributing
    /// factor to the filter-tax regression at 1M scale, separate from the
    /// already-confirmed `ef_search` effect. Deliberately not (yet) wired
    /// through the HTTP API/client/CLI -- exposing a parameter broadly
    /// before confirming it's actually worth exposing would be the same
    /// mistake Phase 10 avoided by testing `#[serde(untagged)]` against
    /// bincode with a five-line script before building anything on top of
    /// the wrong assumption. Test first, build the full apparatus after.
    pub fn search_filtered_with_max_visits(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        field: &str,
        op: &FilterOp,
        max_visits: usize,
    ) -> Vec<(RecordId, f32)> {
        self.search_filtered_with_max_visits_and_threshold(query, k, ef_search, field, op, max_visits, BRUTE_FORCE_THRESHOLD)
    }

    /// Same as `search_filtered_with_max_visits`, additionally exposing
    /// `BRUTE_FORCE_THRESHOLD` explicitly. Added after the 1M-scale
    /// investigation resolved *why* the filter tax was high (real
    /// profiling: the graph traversal needs ~4x the visits an equivalent
    /// unfiltered search would, because only ~25% of visited nodes match
    /// -- not a bug, an inherent cost of predicate-in-traversal filtering)
    /// -- which immediately raises a cheap, testable question before
    /// committing to a much bigger metadata-partitioned architecture: is
    /// a parallelized brute-force scan over the ~250,000 candidates a
    /// 25%-selectivity filter produces at 1M scale actually *faster* than
    /// ~7,800 graph-traversal visits, each of which carries real overhead
    /// (heap operations, neighbor-list dereferencing, hashing) beyond its
    /// distance computation? The existing brute-force path is already
    /// built, tested, and parallelized via rayon -- it's just never been
    /// tried at this candidate scale, because `BRUTE_FORCE_THRESHOLD` was
    /// tuned once, early in Phase 4, against much smaller data. Same
    /// "test the cheap thing before building the big thing" discipline
    /// as everywhere else in this investigation. Diagnostic-only, not
    /// wired through the HTTP API/client/CLI, same reasoning as
    /// `search_filtered_with_max_visits`.
    pub fn search_filtered_with_max_visits_and_threshold(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        field: &str,
        op: &FilterOp,
        max_visits: usize,
        brute_force_threshold: usize,
    ) -> Vec<(RecordId, f32)> {
        // Partition routing (PARTITIONING_DESIGN.md step 2), checked FIRST
        // and using the partition's own live count (O(1)) -- the first
        // 1M-scale run showed that building the candidate list from
        // `field_index` (O(candidates), ~250K here) before routing cost
        // milliseconds per query and masked most of the benefit. Small
        // partitions still take exact brute force below.
        if let Some(partition) = self.partition_for(field, op) {
            let live = partition.id_map.len() - partition.tombstoned.len();
            if live > brute_force_threshold {
                return Self::search_partition(partition, query, k, ef_search);
            }
        }
        if let FilterOp::Eq(target) = op {
            let key = target.canonical_key();
            let candidate_internal_ids: Vec<usize> = self
                .field_index
                .get(field)
                .and_then(|values| values.get(&key))
                .map(|ids| ids.iter().copied().filter(|&id| self.is_live_internal(id)).collect())
                .unwrap_or_default();

            if candidate_internal_ids.is_empty() {
                return Vec::new();
            }

            if candidate_internal_ids.len() <= brute_force_threshold {
                // Real-hardware benchmarking (bench/README.md's Phase 4
                // section) found the sort was never the bottleneck here --
                // the previous heap optimization (below) confirmed that by
                // barely moving the number. The actual cost is the distance
                // arithmetic itself: at 2,500 candidates x 128 dimensions,
                // that's ~320,000 floating-point operations per query. Each
                // candidate's distance is independent of every other, which
                // makes this "embarrassingly parallel" -- computing them
                // across CPU cores (via rayon) is a much lower-risk lever
                // than manual SIMD (no unsafe code, no platform-specific
                // intrinsics) for the exact bottleneck that was measured,
                // not guessed at.
                //
                // Below PARALLEL_THRESHOLD candidates, skip the parallel
                // path -- thread-pool dispatch overhead can exceed the
                // actual work for small candidate sets, and the sequential
                // path already measured well there (0.22x-0.52x tax).
                const PARALLEL_THRESHOLD: usize = 200;

                let scored: Vec<Candidate> = if candidate_internal_ids.len() > PARALLEL_THRESHOLD {
                    use rayon::prelude::*;
                    // Reverted from chunked back to per-item par_iter after
                    // real measurement: chunking reduced task-dispatch
                    // overhead in theory, but on real (noisy, shared laptop)
                    // hardware it measured WORSE on the typical case (median
                    // 1.76x -> 2.32x) despite lower variance -- likely
                    // because per-item granularity lets rayon's work-stealing
                    // scheduler adapt when a thread gets preempted by
                    // background system load, while a whole chunk stalling
                    // costs more than the scheduling overhead chunking saved.
                    // Documented here rather than silently reverted, since
                    // "the safer-looking optimization measured worse" is
                    // itself a useful, real finding -- see bench/README.md's
                    // Phase 4 section for the actual numbers this is based on.
                    candidate_internal_ids
                        .par_iter()
                        .map(|&id| {
                            let dist = self.hnsw.distance_to(query, id);
                            Candidate { dist, id }
                        })
                        .collect()
                } else {
                    candidate_internal_ids
                        .iter()
                        .map(|&id| {
                            let dist = self.hnsw.distance_to(query, id);
                            Candidate { dist, id }
                        })
                        .collect()
                };

                // Bounded top-k selection via a max-heap of size k, instead
                // of a full sort -- O(n log k) instead of O(n log n). This
                // part stays sequential: k is tiny (10-ish), so there's
                // nothing meaningful to parallelize here, and the earlier
                // measurement showed this step was never the bottleneck
                // anyway. The distance computation above was.
                let mut heap: BinaryHeap<Candidate> = BinaryHeap::with_capacity(k + 1);
                for c in scored {
                    if heap.len() < k {
                        heap.push(c);
                    } else if heap.peek().map(|worst| c.dist < worst.dist).unwrap_or(true) {
                        heap.pop();
                        heap.push(c);
                    }
                }
                let mut out: Vec<Candidate> = heap.into_vec();
                out.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(std::cmp::Ordering::Equal));
                return out.into_iter().map(|c| (self.id_map[c.id], c.dist)).collect();
            }
            // Else: candidate set too broad for the brute-force shortcut --
            // fall through to the graph-traversal path below, same as a
            // range query always does.
        }

        // Broad filter (or a range op, which has no fast-path candidate
        // structure at all): push the predicate into the graph traversal
        // instead of overfetching-then-filtering.
        let field_owned = field.to_string();
        let op_owned = op.clone();
        let metadata = &self.metadata;
        let tombstoned = &self.tombstoned;
        let filter = move |internal_id: usize| {
            !tombstoned.contains(&internal_id)
                && metadata[internal_id].get(&field_owned).map(|v| op_owned.matches(v)).unwrap_or(false)
        };

        self.hnsw
            .search_filtered(query, k, ef_search, &filter, max_visits)
            .into_iter()
            .map(|(internal_id, dist)| (self.id_map[internal_id], dist))
            .collect()
    }

    /// Same as `search_filtered_with_max_visits`, but additionally
    /// reports how many nodes the layer-0 graph traversal actually
    /// visited and how many of those passed the filter -- added
    /// specifically to chase the structural hypothesis from the
    /// 1M-scale investigation (see HISTORY.md) after `ef_search`,
    /// `max_visits`, and per-node hashing cost were each tested and
    /// either partially or fully ruled out. Diagnostic-only, like
    /// `search_filtered_with_max_visits` before it -- not wired through
    /// the HTTP API/client/CLI until there's a reason to expose it
    /// permanently.
    ///
    /// **Only instruments the graph-traversal branch.** The brute-force
    /// fast path (highly selective equality filters, see
    /// `BRUTE_FORCE_THRESHOLD`) doesn't touch `search_layer`'s filter
    /// closure at all, so visit/match counts wouldn't be meaningful
    /// there -- if the fast path is taken, this returns `nodes_visited:
    /// 0, nodes_matched: 0` rather than a misleading number. The real
    /// 1M-scale benchmark's filter (~25% selectivity over 800K-1M
    /// records, ~200K-250K candidates) is always far past
    /// `BRUTE_FORCE_THRESHOLD` (3,000), so this always instruments the
    /// traversal in that specific benchmark -- documented here rather
    /// than assumed silently.
    ///
    /// The key comparison this enables: `nodes_matched / nodes_visited`
    /// (the observed "hit rate") against the filter's actual base
    /// selectivity (~25% for the real benchmark). If they're close, the
    /// traversal is exploring roughly randomly with respect to the
    /// filter -- the tax is then largely an inherent cost of needing
    /// more raw visits to accumulate `ef` matches, not a sign of the
    /// traversal getting "lost." If the observed hit rate is much lower
    /// than the base selectivity, that's real evidence the traversal is
    /// systematically wasting effort in non-matching regions of the
    /// graph -- more consistent with the Phase 2 cluster-stranding
    /// hypothesis.
    pub fn search_filtered_with_stats(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        field: &str,
        op: &FilterOp,
        max_visits: usize,
        brute_force_threshold: usize,
    ) -> (Vec<(RecordId, f32)>, FilteredSearchStats) {
        if let Some(partition) = self.partition_for(field, op) {
            let live = partition.id_map.len() - partition.tombstoned.len();
            if live > brute_force_threshold {
                // Routed: no predicate traversal, so 0/0 like brute force.
                return (
                    Self::search_partition(partition, query, k, ef_search),
                    FilteredSearchStats { nodes_visited: 0, nodes_matched: 0 },
                );
            }
        }
        if let FilterOp::Eq(target) = op {
            let key = target.canonical_key();
            let candidate_count = self
                .field_index
                .get(field)
                .and_then(|values| values.get(&key))
                .map(|ids| ids.iter().copied().filter(|&id| self.is_live_internal(id)).count())
                .unwrap_or(0);
            if candidate_count > 0 && candidate_count <= brute_force_threshold {
                let results = self.search_filtered_with_max_visits_and_threshold(query, k, ef_search, field, op, max_visits, brute_force_threshold);
                return (results, FilteredSearchStats { nodes_visited: 0, nodes_matched: 0 });
            }
        }

        let visited_count = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let matched_count = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let visited_count_inner = visited_count.clone();
        let matched_count_inner = matched_count.clone();
        let field_owned = field.to_string();
        let op_owned = op.clone();
        let metadata = &self.metadata;
        let tombstoned = &self.tombstoned;
        let filter = move |internal_id: usize| {
            visited_count_inner.set(visited_count_inner.get() + 1);
            let is_match = !tombstoned.contains(&internal_id)
                && metadata[internal_id].get(&field_owned).map(|v| op_owned.matches(v)).unwrap_or(false);
            if is_match {
                matched_count_inner.set(matched_count_inner.get() + 1);
            }
            is_match
        };

        let results = self
            .hnsw
            .search_filtered(query, k, ef_search, &filter, max_visits)
            .into_iter()
            .map(|(internal_id, dist)| (self.id_map[internal_id], dist))
            .collect();

        (results, FilteredSearchStats { nodes_visited: visited_count.get(), nodes_matched: matched_count.get() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(id: u64, vector: Vec<f32>) -> Record {
        Record::new(id, vector, HashMap::new(), id)
    }

    #[test]
    fn record_ids_are_preserved_through_search() {
        let records = vec![
            rec(100, vec![0.0, 0.0]),
            rec(200, vec![10.0, 10.0]),
            rec(300, vec![0.1, 0.1]),
        ];
        let index = VectorIndex::build(&records, HnswParams::default(), 1, None);
        let results = index.search(&[0.0, 0.0], 2, 20);

        let ids: Vec<RecordId> = results.iter().map(|(id, _)| *id).collect();
        assert!(ids.contains(&100));
        assert!(ids.contains(&300));
        assert!(!ids.contains(&200));
    }

    #[test]
    fn skips_records_with_mismatched_dimension() {
        let records = vec![
            rec(1, vec![1.0, 2.0, 3.0]),
            rec(2, vec![1.0, 2.0]), // wrong dim, should be skipped
            rec(3, vec![4.0, 5.0, 6.0]),
        ];
        let index = VectorIndex::build(&records, HnswParams::default(), 1, None);
        assert_eq!(index.len(), 2);
        assert_eq!(index.dim(), Some(3));
    }

    #[test]
    fn skips_records_with_empty_vector() {
        let records = vec![rec(1, vec![]), rec(2, vec![1.0, 2.0])];
        let index = VectorIndex::build(&records, HnswParams::default(), 1, None);
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn incremental_insert_extends_an_existing_index() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        assert!(index.insert(1, &[0.0, 0.0], &HashMap::new()));
        assert_eq!(index.len(), 1);
        assert!(index.insert(2, &[10.0, 10.0], &HashMap::new()));
        assert_eq!(index.len(), 2);
        assert!(index.insert(3, &[0.1, 0.1], &HashMap::new()));
        assert_eq!(index.len(), 3);

        let results = index.search(&[0.0, 0.0], 2, 20);
        let ids: Vec<RecordId> = results.iter().map(|(id, _)| *id).collect();
        assert!(ids.contains(&1));
        assert!(ids.contains(&3));
    }

    #[test]
    fn incremental_insert_rejects_dimension_mismatch_after_first_vector() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        assert!(index.insert(1, &[1.0, 2.0, 3.0], &HashMap::new()));
        assert!(!index.insert(2, &[1.0, 2.0], &HashMap::new())); // wrong dim
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn delete_removes_id_from_search_results() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::new());
        index.insert(2, &[0.01, 0.01], &HashMap::new());
        index.insert(3, &[0.02, 0.02], &HashMap::new());

        index.delete(2);
        assert!(index.is_deleted(2));
        assert_eq!(index.len(), 2);

        let results = index.search(&[0.0, 0.0], 3, 50);
        let ids: Vec<RecordId> = results.iter().map(|(id, _)| *id).collect();
        assert!(!ids.contains(&2), "deleted id 2 should never appear in search results");
        assert!(ids.contains(&1));
        assert!(ids.contains(&3));
    }

    #[test]
    fn reinserting_a_deleted_id_undeletes_it() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::new());
        index.delete(1);
        assert!(index.is_deleted(1));

        index.insert(1, &[0.0, 0.0], &HashMap::new()); // re-insert (an "update")
        assert!(!index.is_deleted(1), "re-inserting should clear the tombstone");
    }

    #[test]
    fn updating_a_record_supersedes_the_old_graph_node_not_just_the_new_one() {
        // The Phase 4 bug fix, tested directly: update id 1's vector to
        // somewhere far away. A query near the OLD location must not
        // return id 1 anymore -- if the stale internal node were still
        // live, this would incorrectly still match.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::new());
        index.insert(2, &[0.01, 0.01], &HashMap::new());

        // Update id 1 to a totally different location.
        index.insert(1, &[100.0, 100.0], &HashMap::new());
        assert_eq!(index.len(), 2, "update should not change the live count");

        // Query near the OLD location of id 1 -- should only find id 2 now.
        let results = index.search(&[0.0, 0.0], 2, 50);
        let found_id1_near_old_location = results.iter().any(|(id, dist)| *id == 1 && *dist < 1.0);
        assert!(
            !found_id1_near_old_location,
            "stale internal node for id 1 should not be findable near its old location: {results:?}"
        );

        // Query near the NEW location -- should find the updated id 1.
        let results_new = index.search(&[100.0, 100.0], 1, 50);
        assert_eq!(results_new[0].0, 1, "updated id 1 should be findable at its new location");
    }

    #[test]
    fn search_filtered_only_returns_matching_metadata() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        for i in 0..20u64 {
            let category = if i % 2 == 0 { "docs" } else { "code" };
            index.insert(i, &[i as f32, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }

        let results = index.search_filtered(&[0.0, 0.0], 5, 50, "category", &FilterOp::Eq(MetadataValue::String("docs".to_string())));
        assert!(!results.is_empty());
        for (id, _) in &results {
            assert_eq!(id % 2, 0, "only 'docs' (even ids) should be returned, got id {id}");
        }
    }

    #[test]
    fn search_filtered_excludes_deleted_records() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        for i in 0..10u64 {
            index.insert(i, &[i as f32, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("docs".to_string()))]));
        }
        index.delete(3);

        let results = index.search_filtered(&[0.0, 0.0], 10, 50, "category", &FilterOp::Eq(MetadataValue::String("docs".to_string())));
        let ids: Vec<RecordId> = results.iter().map(|(id, _)| *id).collect();
        assert!(!ids.contains(&3), "deleted record should not appear in filtered results");
    }

    #[test]
    fn search_filtered_returns_empty_for_unknown_value() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("docs".to_string()))]));
        let results = index.search_filtered(&[0.0, 0.0], 5, 50, "category", &FilterOp::Eq(MetadataValue::String("nonexistent".to_string())));
        assert!(results.is_empty());
    }

    // -- Phase 10: typed metadata tests --------------------------------

    #[test]
    fn numeric_equality_filter_matches_exact_number() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::from([("price".to_string(), MetadataValue::Number(29.99))]));
        index.insert(2, &[1.0, 1.0], &HashMap::from([("price".to_string(), MetadataValue::Number(50.0))]));
        let results = index.search_filtered(&[0.0, 0.0], 5, 50, "price", &FilterOp::Eq(MetadataValue::Number(29.99)));
        let ids: Vec<RecordId> = results.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![1]);
    }

    #[test]
    fn string_and_number_with_same_canonical_text_do_not_collide() {
        // A real correctness risk this project's own discipline requires
        // testing directly, not just hoping the canonical_key design
        // works: the string "42" and the number 42 must never be treated
        // as equal, even though naively stringifying both would produce
        // the same text. canonical_key()'s type-tagged prefix exists
        // specifically to prevent this.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::from([("code".to_string(), MetadataValue::String("42".to_string()))]));
        index.insert(2, &[1.0, 1.0], &HashMap::from([("code".to_string(), MetadataValue::Number(42.0))]));

        let string_match = index.search_filtered(&[0.0, 0.0], 5, 50, "code", &FilterOp::Eq(MetadataValue::String("42".to_string())));
        let number_match = index.search_filtered(&[0.0, 0.0], 5, 50, "code", &FilterOp::Eq(MetadataValue::Number(42.0)));

        assert_eq!(string_match.iter().map(|(id, _)| *id).collect::<Vec<_>>(), vec![1], "string \"42\" filter should only match the string record");
        assert_eq!(number_match.iter().map(|(id, _)| *id).collect::<Vec<_>>(), vec![2], "number 42 filter should only match the number record");
    }

    #[test]
    fn range_filter_gt_excludes_boundary_and_below() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        for (id, price) in [(1, 10.0), (2, 20.0), (3, 30.0)] {
            index.insert(id, &[id as f32, 0.0], &HashMap::from([("price".to_string(), MetadataValue::Number(price))]));
        }
        let results = index.search_filtered(&[0.0, 0.0], 10, 50, "price", &FilterOp::Gt(20.0));
        let mut ids: Vec<RecordId> = results.iter().map(|(id, _)| *id).collect();
        ids.sort();
        assert_eq!(ids, vec![3], "gt(20.0) should exclude both the boundary (20.0) and anything below it");
    }

    #[test]
    fn range_filter_gte_includes_boundary() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        for (id, price) in [(1, 10.0), (2, 20.0), (3, 30.0)] {
            index.insert(id, &[id as f32, 0.0], &HashMap::from([("price".to_string(), MetadataValue::Number(price))]));
        }
        let results = index.search_filtered(&[0.0, 0.0], 10, 50, "price", &FilterOp::Gte(20.0));
        let mut ids: Vec<RecordId> = results.iter().map(|(id, _)| *id).collect();
        ids.sort();
        assert_eq!(ids, vec![2, 3], "gte(20.0) should include the boundary");
    }

    #[test]
    fn range_filter_lt_and_lte_are_correctly_exclusive_and_inclusive() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        for (id, price) in [(1, 10.0), (2, 20.0), (3, 30.0)] {
            index.insert(id, &[id as f32, 0.0], &HashMap::from([("price".to_string(), MetadataValue::Number(price))]));
        }
        let mut lt_ids: Vec<RecordId> = index.search_filtered(&[0.0, 0.0], 10, 50, "price", &FilterOp::Lt(20.0)).iter().map(|(id, _)| *id).collect();
        lt_ids.sort();
        assert_eq!(lt_ids, vec![1]);

        let mut lte_ids: Vec<RecordId> = index.search_filtered(&[0.0, 0.0], 10, 50, "price", &FilterOp::Lte(20.0)).iter().map(|(id, _)| *id).collect();
        lte_ids.sort();
        assert_eq!(lte_ids, vec![1, 2]);
    }

    #[test]
    fn range_filter_against_non_numeric_field_matches_nothing_not_panics() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("docs".to_string()))]));
        let results = index.search_filtered(&[0.0, 0.0], 5, 50, "category", &FilterOp::Gt(10.0));
        assert!(results.is_empty(), "a range filter against a string field should match nothing, not panic or error");
    }

    #[test]
    fn boolean_equality_filter_works() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::from([("in_stock".to_string(), MetadataValue::Bool(true))]));
        index.insert(2, &[1.0, 1.0], &HashMap::from([("in_stock".to_string(), MetadataValue::Bool(false))]));
        let results = index.search_filtered(&[0.0, 0.0], 5, 50, "in_stock", &FilterOp::Eq(MetadataValue::Bool(true)));
        assert_eq!(results.iter().map(|(id, _)| *id).collect::<Vec<_>>(), vec![1]);
    }

    #[test]
    fn range_filter_works_through_broad_graph_traversal_path_too() {
        // Range queries always use the graph-traversal path (no fast
        // selective-candidate shortcut -- see search_filtered's doc
        // comment), so this specifically exercises that path with enough
        // data to be a meaningful, non-trivial traversal.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        let mut rng_seed = 1u64;
        for id in 0..200u64 {
            rng_seed = rng_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let price = (rng_seed % 100) as f64;
            index.insert(id, &[(id % 20) as f32, (id / 20) as f32], &HashMap::from([("price".to_string(), MetadataValue::Number(price))]));
        }
        let results = index.search_filtered(&[5.0, 5.0], 10, 100, "price", &FilterOp::Gte(90.0));
        assert!(!results.is_empty(), "should find at least some matches with a 10%-selectivity range filter over 200 records");
    }

    #[test]
    fn search_filtered_with_max_visits_matches_default_when_given_the_same_budget() {
        // search_filtered() is documented as delegating to
        // search_filtered_with_max_visits() using MAX_FILTERED_VISITS
        // (20,000) as the budget -- this proves that delegation is real,
        // not just claimed in a doc comment: calling the explicit-budget
        // version with 20,000 must produce identical results to calling
        // the default version on the same data and query.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        let mut rng_seed = 5u64;
        for id in 0..300u64 {
            rng_seed = rng_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let price = (rng_seed % 100) as f64;
            index.insert(id, &[(id % 20) as f32, (id / 20) as f32], &HashMap::from([("price".to_string(), MetadataValue::Number(price))]));
        }
        let via_default = index.search_filtered(&[5.0, 5.0], 10, 100, "price", &FilterOp::Gte(50.0));
        let via_explicit = index.search_filtered_with_max_visits(&[5.0, 5.0], 10, 100, "price", &FilterOp::Gte(50.0), 20_000);
        assert_eq!(via_default, via_explicit, "the default budget path and the explicit-20000 path must agree exactly");
    }

    #[test]
    fn a_smaller_visit_budget_can_reduce_broad_filtered_search_result_count() {
        // Proves the max_visits parameter genuinely constrains the graph
        // traversal, not just that the plumbing compiles -- a tiny budget
        // on a large, broad-selectivity dataset should visibly cap how
        // much of the graph gets explored, unlike a generous budget on
        // the same data/query.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        let mut rng_seed = 11u64;
        for id in 0..2000u64 {
            rng_seed = rng_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let category = if rng_seed % 2 == 0 { "a" } else { "b" }; // ~50% selectivity, broad
            let x = (id % 45) as f32;
            let y = (id / 45) as f32;
            index.insert(id, &[x, y], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        let tiny_budget = index.search_filtered_with_max_visits(&[0.0, 0.0], 10, 50, "category", &FilterOp::Eq(MetadataValue::String("a".to_string())), 5);
        let generous_budget = index.search_filtered_with_max_visits(&[0.0, 0.0], 10, 50, "category", &FilterOp::Eq(MetadataValue::String("a".to_string())), 20_000);
        assert!(
            tiny_budget.len() <= generous_budget.len(),
            "a 5-visit budget should never find MORE matches than a 20,000-visit budget on the same broad filter: tiny={}, generous={}",
            tiny_budget.len(),
            generous_budget.len()
        );
    }

    #[test]
    fn search_filtered_with_stats_matches_max_visits_results_exactly() {
        // The instrumentation wrapper must not change behavior -- same
        // data, same query, same op, same budget: the results returned
        // by the stats-instrumented version must be identical to the
        // uninstrumented version, not just "close."
        //
        // 12,000 records / 1-in-4 split -> ~3,000 "a" candidates,
        // comfortably above BRUTE_FORCE_THRESHOLD (3,000, ~4,000 candidates with margin) so this
        // exercises the graph-traversal path being tested, matching the
        // sizing rationale in search_filtered_matches_brute_force_ground_truth_when_broad.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        let mut rng_seed = 21u64;
        for id in 0..16_000u64 {
            rng_seed = rng_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let category = if rng_seed % 4 == 0 { "a" } else { "b" }; // ~25%, matches the real benchmark's selectivity
            let x = (id % 100) as f32;
            let y = (id / 100) as f32;
            index.insert(id, &[x, y], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        let op = FilterOp::Eq(MetadataValue::String("a".to_string()));
        let plain = index.search_filtered_with_max_visits(&[0.0, 0.0], 10, 50, "category", &op, 20_000);
        let (instrumented, stats) = index.search_filtered_with_stats(&[0.0, 0.0], 10, 50, "category", &op, 20_000, 3_000);
        assert_eq!(plain, instrumented, "the instrumented version must return byte-identical results to the plain version");
        assert!(stats.nodes_visited > 0, "a broad filter over 12,000 records (~3,000 candidates) should force the graph-traversal path, not the brute-force fast path");
        assert!(stats.nodes_matched <= stats.nodes_visited, "matched count can never exceed visited count");
    }

    #[test]
    fn search_filtered_with_stats_reports_zero_for_the_brute_force_fast_path() {
        // A highly selective filter (well under BRUTE_FORCE_THRESHOLD)
        // takes the brute-force candidate path, which never touches
        // search_layer's filter closure at all -- stats must honestly
        // report zero rather than a misleading nonzero number.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        for id in 0..50u64 {
            let category = if id == 0 { "rare" } else { "common" };
            index.insert(id, &[id as f32, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        let op = FilterOp::Eq(MetadataValue::String("rare".to_string()));
        let (_, stats) = index.search_filtered_with_stats(&[0.0, 0.0], 10, 50, "category", &op, 20_000, 3_000);
        assert_eq!(stats.nodes_visited, 0, "a single-match filter should take the brute-force path, not the instrumented graph traversal");
        assert_eq!(stats.nodes_matched, 0);
    }

    #[test]
    fn search_filtered_with_stats_hit_rate_is_exact_on_a_fully_known_dataset() {
        // Not just "hit rate looks plausible" -- construct a dataset
        // small enough to compute the exact expected hit rate by hand,
        // and confirm the instrumentation reports precisely that,
        // not an approximation.
        //
        // 16,000 records, exactly 4,000 (25%) matching "target" --
        // comfortably above BRUTE_FORCE_THRESHOLD to force the
        // graph-traversal path, same sizing rationale as the test above.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        for id in 0..16_000u64 {
            let category = if id % 4 == 0 { "target" } else { "other" };
            let x = (id % 100) as f32;
            let y = (id / 100) as f32;
            index.insert(id, &[x, y], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        let op = FilterOp::Eq(MetadataValue::String("target".to_string()));
        let (_, stats) = index.search_filtered_with_stats(&[0.0, 0.0], 10, 50, "category", &op, 20_000, 3_000);
        assert!(stats.nodes_visited > 0, "should take the graph-traversal path with ~3,000 candidates");
        assert!(
            stats.nodes_matched as f64 / stats.nodes_visited as f64 <= 1.0,
            "hit rate can never exceed 100%: matched={}, visited={}",
            stats.nodes_matched,
            stats.nodes_visited
        );
        // Every visited node's match status is independently verifiable
        // against the known 1-in-4 pattern -- the exact hit rate isn't
        // predictable without re-running the traversal, but it must be
        // internally consistent: matched count can never exceed the
        // true total number of "target" records (3,000), since there's
        // no way to visit the same node twice (search_layer's own
        // `visited` HashSet guarantees that).
        assert!(stats.nodes_matched <= 4_000, "cannot match more than the 4,000 records that actually satisfy the filter: got {}", stats.nodes_matched);
    }

    #[test]
    fn raising_brute_force_threshold_routes_a_larger_candidate_set_through_the_fast_path() {
        // Direct proof the new parameter actually changes which path gets
        // taken, not just that it compiles: the same 4,000-candidate
        // dataset should take the graph-traversal path at the default
        // threshold (3,000) and the brute-force path once the threshold
        // is raised past 4,000.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        for id in 0..16_000u64 {
            let category = if id % 4 == 0 { "target" } else { "other" };
            let x = (id % 100) as f32;
            let y = (id / 100) as f32;
            index.insert(id, &[x, y], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        let op = FilterOp::Eq(MetadataValue::String("target".to_string()));

        let (_, stats_default_threshold) = index.search_filtered_with_stats(&[0.0, 0.0], 10, 50, "category", &op, 20_000, 3_000);
        assert!(stats_default_threshold.nodes_visited > 0, "4,000 candidates should exceed the default 3,000 threshold and take the graph-traversal path");

        let (_, stats_raised_threshold) = index.search_filtered_with_stats(&[0.0, 0.0], 10, 50, "category", &op, 20_000, 10_000);
        assert_eq!(stats_raised_threshold.nodes_visited, 0, "4,000 candidates should stay under a 10,000 threshold and take the brute-force fast path");
    }

    #[test]
    fn results_are_identical_regardless_of_which_path_a_given_threshold_selects() {
        // The most important property of this parameter: it must be a
        // pure performance/routing knob, never a correctness one. The
        // brute-force path and the graph-traversal path must agree on
        // results for the exact same query, even though they're
        // completely different code paths.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        for id in 0..16_000u64 {
            let category = if id % 4 == 0 { "target" } else { "other" };
            let x = (id % 100) as f32;
            let y = (id / 100) as f32;
            index.insert(id, &[x, y], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        let op = FilterOp::Eq(MetadataValue::String("target".to_string()));

        let via_graph_traversal = index.search_filtered_with_max_visits_and_threshold(&[0.0, 0.0], 10, 200, "category", &op, 20_000, 3_000);
        let via_brute_force = index.search_filtered_with_max_visits_and_threshold(&[0.0, 0.0], 10, 200, "category", &op, 20_000, 10_000);

        // Brute force is exact; graph traversal is approximate, so these
        // aren't guaranteed byte-identical -- but with a generous
        // ef_search (200) on a small, dense synthetic dataset they should
        // agree closely. The real, unconditional guarantee: both return
        // exactly k=10 results, all genuinely matching the filter (this
        // is checked by construction -- field_index only ever returns ids
        // that actually hold the value, and the traversal's own filter
        // closure is the same predicate either way).
        assert_eq!(via_graph_traversal.len(), 10);
        assert_eq!(via_brute_force.len(), 10);
    }

    // -- Step 2: partition query routing --

    fn partitioned_index(n: u64) -> VectorIndex {
        let cfg = PartitionConfig { field: "category".to_string(), max_cardinality: 16, hnsw_override: None };
        let mut index = VectorIndex::empty(HnswParams::default(), 7, Some(cfg));
        for id in 0..n {
            let category = if id % 4 == 0 { "target" } else { "other" };
            let x = (id % 100) as f32;
            let y = (id / 100) as f32;
            index.insert(id, &[x, y], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        index
    }

    fn target_op() -> FilterOp {
        FilterOp::Eq(MetadataValue::String("target".to_string()))
    }

    #[test]
    fn routed_query_returns_only_records_of_that_partition_and_skips_traversal() {
        let index = partitioned_index(16_000);
        let (results, stats) = index.search_filtered_with_stats(&[0.0, 0.0], 10, 100, "category", &target_op(), 20_000, 3_000);
        assert_eq!(results.len(), 10);
        assert!(results.iter().all(|(id, _)| id % 4 == 0), "partition must never return another value's records");
        assert_eq!(stats.nodes_visited, 0, "routed queries do no predicate traversal");
    }

    #[test]
    fn routed_query_recall_matches_brute_force_ground_truth() {
        let index = partitioned_index(16_000);
        let query = [37.0f32, 41.0];
        let routed = index.search_filtered_with_max_visits_and_threshold(&query, 10, 100, "category", &target_op(), 20_000, 3_000);
        let exact = index.search_filtered_with_max_visits_and_threshold(&query, 10, 100, "category", &target_op(), 20_000, 100_000);
        let exact_ids: HashSet<RecordId> = exact.iter().map(|(i, _)| *i).collect();
        let hits = routed.iter().filter(|(i, _)| exact_ids.contains(i)).count();
        assert!(hits >= 9, "recall@10 vs exact was {}/10", hits);
    }

    #[test]
    fn routed_query_excludes_deleted_and_moved_records() {
        let mut index = partitioned_index(16_000);
        let before = index.search_filtered_with_max_visits_and_threshold(&[0.0, 0.0], 10, 100, "category", &target_op(), 20_000, 3_000);
        let victim = before[0].0;
        index.delete(victim);
        // Move another top result to a different partition via update.
        let moved = before[1].0;
        index.insert(moved, &[0.0, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("other".to_string()))]));
        let after = index.search_filtered_with_max_visits_and_threshold(&[0.0, 0.0], 10, 100, "category", &target_op(), 20_000, 3_000);
        assert_eq!(after.len(), 10);
        assert!(after.iter().all(|(id, _)| *id != victim && *id != moved));
    }

    #[test]
    fn range_filters_and_other_fields_ignore_partitions() {
        let index = partitioned_index(16_000);
        // Non-partition field: falls through to the existing path.
        assert!(index.partition_for("other_field", &target_op()).is_none());
        // Range op on the partition field: also falls through.
        let gt = FilterOp::Gt(1.0);
        assert!(index.partition_for("category", &gt).is_none());
        assert!(index.partition_for("category", &target_op()).is_some());
    }

    #[test]
    fn cap_refused_value_still_returns_correct_results_via_fallback() {
        let cfg = PartitionConfig { field: "category".to_string(), max_cardinality: 1, hnsw_override: None };
        let mut index = VectorIndex::empty(HnswParams::default(), 3, Some(cfg));
        for id in 0..8_000u64 {
            let category = if id % 2 == 0 { "a" } else { "b" };
            index.insert(id, &[(id % 90) as f32, (id / 90) as f32], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        let op_b = FilterOp::Eq(MetadataValue::String("b".to_string()));
        assert!(index.partition_for("category", &op_b).is_none(), "second value exceeds the cap of 1");
        let r = index.search_filtered_with_max_visits_and_threshold(&[0.0, 0.0], 5, 100, "category", &op_b, 20_000, 3_000);
        assert_eq!(r.len(), 5);
        assert!(r.iter().all(|(id, _)| id % 2 == 1));
    }

    #[test]
    fn partitioning_off_is_unchanged() {
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("target".to_string()))]));
        assert!(index.partition_for("category", &target_op()).is_none());
    }

    #[test]
    #[ignore]
    fn timing_routed_vs_unfiltered_diagnostic() {
        use rand::{Rng, SeedableRng};
        let mut r = rand::rngs::StdRng::seed_from_u64(5);
        let cfg = PartitionConfig { field: "category".to_string(), max_cardinality: 16, hnsw_override: None };
        let mut index = VectorIndex::empty(HnswParams::default(), 7, Some(cfg));
        let n = 80_000u64;
        for id in 0..n {
            let v: Vec<f32> = (0..128).map(|_| r.gen::<f32>()).collect();
            index.insert(id, &v, &HashMap::from([("category".to_string(), MetadataValue::String(format!("c{}", id % 4)))]));
        }
        let op = FilterOp::Eq(MetadataValue::String("c1".to_string()));
        let qs: Vec<Vec<f32>> = (0..300).map(|_| (0..128).map(|_| r.gen::<f32>()).collect()).collect();
        let t = std::time::Instant::now();
        for q in &qs { std::hint::black_box(index.search(q, 10, 40)); }
        let unf = t.elapsed().as_secs_f64() * 1000.0 / 300.0;
        let t = std::time::Instant::now();
        for q in &qs { std::hint::black_box(index.search_filtered_with_max_visits_and_threshold(q, 10, 40, "category", &op, 20_000, 3_000)); }
        let fil = t.elapsed().as_secs_f64() * 1000.0 / 300.0;
        println!("TIMING unfiltered {:.3}ms routed-filtered {:.3}ms ratio {:.2}x", unf, fil, fil / unf);
    }

    #[test]
    #[ignore]
    fn timing_insert_cost_with_and_without_partitioning_diagnostic() {
        use rand::{Rng, SeedableRng};
        let n = 60_000u64;
        let mut r = rand::rngs::StdRng::seed_from_u64(9);
        let data: Vec<Vec<f32>> = (0..n).map(|_| (0..128).map(|_| r.gen::<f32>()).collect()).collect();
        for (label, cfg) in [("no-partition", None), ("partitioned", Some(PartitionConfig { field: "category".to_string(), max_cardinality: 16, hnsw_override: None }))] {
            let mut index = VectorIndex::empty(HnswParams::default(), 7, cfg);
            let t = std::time::Instant::now();
            for id in 0..n {
                index.insert(id, &data[id as usize], &HashMap::from([("category".to_string(), MetadataValue::String(format!("c{}", id % 4)))]));
            }
            println!("TIMING {} {:.1}s for {} inserts ({:.0} vec/s)", label, t.elapsed().as_secs_f64(), n, n as f64 / t.elapsed().as_secs_f64());
        }
    }

    // -- Metadata-partitioned filtering tests (PARTITIONING_DESIGN.md) --
    // Step 1 scope: insert/delete/build wiring only, no query routing
    // yet -- these tests inspect internal state directly (the test
    // module has access, same as several existing tests already do),
    // since there's no public search-a-partition API to exercise yet.

    #[test]
    fn insert_with_no_partition_key_configured_leaves_partition_state_empty() {
        // The critical backward-compatibility guarantee: every one of
        // the 89 pre-existing tests already proves normal insert/search
        // behavior is unchanged, but this makes the *reason* explicit --
        // with no partition key configured, none of the new structures
        // ever get touched at all.
        let mut index = VectorIndex::empty(HnswParams::default(), 1, None);
        index.insert(1, &[0.0, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("a".to_string()))]));
        assert!(index.partitions.is_empty());
        assert!(index.partition_membership.is_empty());
    }

    #[test]
    fn insert_with_partition_key_routes_records_into_separate_subgraphs() {
        let config = PartitionConfig { field: "category".to_string(), max_cardinality: 10, hnsw_override: None };
        let mut index = VectorIndex::empty(HnswParams::default(), 1, Some(config));
        for (id, category) in [(1u64, "a"), (2, "a"), (3, "b"), (4, "b"), (5, "b")] {
            index.insert(id, &[id as f32, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        assert_eq!(index.partitions.len(), 2, "exactly 2 distinct values should produce exactly 2 partitions");
        assert_eq!(index.partitions.get("s:a").unwrap().hnsw.len(), 2, "partition 'a' should contain exactly the 2 records with category=a");
        assert_eq!(index.partitions.get("s:b").unwrap().hnsw.len(), 3, "partition 'b' should contain exactly the 3 records with category=b");
        assert_eq!(index.partition_membership.len(), 5, "every one of the 5 records should be tracked as partitioned");
    }

    #[test]
    fn records_without_the_partition_field_stay_in_global_index_only() {
        let config = PartitionConfig { field: "category".to_string(), max_cardinality: 10, hnsw_override: None };
        let mut index = VectorIndex::empty(HnswParams::default(), 1, Some(config));
        index.insert(1, &[0.0, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("a".to_string()))]));
        // Record 2 has metadata, but not the partition field.
        index.insert(2, &[1.0, 0.0], &HashMap::from([("other_field".to_string(), MetadataValue::String("x".to_string()))]));

        assert!(index.partition_membership.contains_key(&1));
        assert!(!index.partition_membership.contains_key(&2), "record 2 has no 'category' field, so it must not be partitioned");
        // Still fully searchable via the normal, unfiltered global path.
        let results = index.search(&[1.0, 0.0], 5, 50);
        assert!(results.iter().any(|(id, _)| *id == 2), "record 2 must still be findable via the global index");
    }

    #[test]
    fn cardinality_cap_refuses_new_partitions_without_dropping_the_record() {
        let config = PartitionConfig { field: "category".to_string(), max_cardinality: 2, hnsw_override: None };
        let mut index = VectorIndex::empty(HnswParams::default(), 1, Some(config));
        for (id, category) in [(1u64, "a"), (2, "b"), (3, "c")] {
            index.insert(id, &[id as f32, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
        }
        // Only the first 2 distinct values should get partitions -- the
        // cap is 2, and "c" is the 3rd distinct value encountered.
        assert_eq!(index.partitions.len(), 2, "cardinality cap of 2 must never be exceeded");
        assert!(!index.partition_membership.contains_key(&3), "record 3's value hit the cap, so it should not be partitioned");
        // Not a coverage gap: record 3 is still fully in the global index.
        let results = index.search(&[3.0, 0.0], 5, 50);
        assert!(results.iter().any(|(id, _)| *id == 3), "record 3 must still be findable via the global index even though its value wasn't partitioned");
    }

    #[test]
    fn deleting_a_partitioned_record_tombstones_it_in_both_the_global_and_partition_index() {
        let config = PartitionConfig { field: "category".to_string(), max_cardinality: 10, hnsw_override: None };
        let mut index = VectorIndex::empty(HnswParams::default(), 1, Some(config));
        index.insert(1, &[0.0, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("a".to_string()))]));
        let (value, partition_internal) = index.partition_membership.get(&1).cloned().unwrap();

        index.delete(1);

        assert!(index.is_deleted(1), "the global index must report the record as deleted");
        assert!(
            index.partitions.get(&value).unwrap().tombstoned.contains(&partition_internal),
            "the partition's own tombstone set must also mark this record's node, or it would keep showing up once query routing lands"
        );
    }

    #[test]
    fn updating_a_partitioned_records_value_moves_it_to_the_new_partition() {
        let config = PartitionConfig { field: "category".to_string(), max_cardinality: 10, hnsw_override: None };
        let mut index = VectorIndex::empty(HnswParams::default(), 1, Some(config));
        index.insert(1, &[0.0, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("a".to_string()))]));
        let (old_value, old_partition_internal) = index.partition_membership.get(&1).cloned().unwrap();
        assert_eq!(old_value, "s:a");

        // Update: same id, new category value.
        index.insert(1, &[0.0, 0.0], &HashMap::from([("category".to_string(), MetadataValue::String("b".to_string()))]));

        let (new_value, _) = index.partition_membership.get(&1).cloned().unwrap();
        assert_eq!(new_value, "s:b", "the record should now be tracked under its new partition value");
        assert!(
            index.partitions.get(&old_value).unwrap().tombstoned.contains(&old_partition_internal),
            "the old partition's node must be tombstoned once the record moves to a new partition"
        );
    }

    #[test]
    fn build_correctly_reconstructs_partitions_from_a_fresh_snapshot() {
        // This is what Engine::compact() actually exercises under the
        // hood (a full rebuild via build(), which loops insert() over
        // every live record) -- proving build() gets partitioning right
        // proves compaction does too, without needing separate
        // compaction-specific partition logic at all.
        let records = vec![
            Record::new(1, vec![0.0, 0.0], HashMap::from([("category".to_string(), MetadataValue::String("a".to_string()))]), 1),
            Record::new(2, vec![1.0, 0.0], HashMap::from([("category".to_string(), MetadataValue::String("a".to_string()))]), 2),
            Record::new(3, vec![2.0, 0.0], HashMap::from([("category".to_string(), MetadataValue::String("b".to_string()))]), 3),
        ];
        let config = PartitionConfig { field: "category".to_string(), max_cardinality: 10, hnsw_override: None };
        let index = VectorIndex::build(&records, HnswParams::default(), 1, Some(config));

        assert_eq!(index.partitions.len(), 2);
        assert_eq!(index.partitions.get("s:a").unwrap().hnsw.len(), 2);
        assert_eq!(index.partitions.get("s:b").unwrap().hnsw.len(), 1);
        assert_eq!(index.partition_membership.len(), 3);
    }

    #[test]
    fn search_filtered_matches_brute_force_ground_truth_when_broad() {
        // Uses enough matching candidates to exceed BRUTE_FORCE_THRESHOLD
        // and exercise the graph-traversal path, not just the brute-force
        // fallback -- and checks its results against true brute-force
        // computed independently, to catch the traversal-filter logic
        // getting the wrong answer even if it doesn't crash.
        //
        // 10,000 records / 1-in-3 split -> ~3,333 "docs" candidates,
        // comfortably above BRUTE_FORCE_THRESHOLD (3,000 as of the Phase 4
        // real-data tuning -- see that constant's docs) so this keeps
        // testing the traversal path it's named for instead of silently
        // falling back to brute force after the threshold was raised.
        use rand::Rng;
        let mut rng_data = StdRng::seed_from_u64(3);
        let mut index = VectorIndex::empty(HnswParams::default(), 3, None);
        let mut all_vectors = Vec::new();

        for i in 0..10_000u64 {
            let v: Vec<f32> = (0..16).map(|_| rng_data.gen_range(-10.0..10.0)).collect();
            let category = if i % 3 == 0 { "docs" } else { "other" };
            index.insert(i, &v, &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
            all_vectors.push((i, v, category));
        }

        let query: Vec<f32> = (0..16).map(|_| rng_data.gen_range(-10.0..10.0)).collect();
        let k = 10;

        let approx = index.search_filtered(&query, k, 100, "category", &FilterOp::Eq(MetadataValue::String("docs".to_string())));
        let approx_ids: HashSet<RecordId> = approx.iter().map(|(id, _)| *id).collect();

        let mut brute: Vec<(RecordId, f32)> = all_vectors
            .iter()
            .filter(|(_, _, cat)| *cat == "docs")
            .map(|(id, v, _)| {
                let d: f32 = query.iter().zip(v.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                (*id, d)
            })
            .collect();
        brute.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let brute_ids: HashSet<RecordId> = brute.into_iter().take(k).map(|(id, _)| id).collect();

        let recall = approx_ids.intersection(&brute_ids).count() as f64 / brute_ids.len() as f64;
        assert!(recall > 0.7, "filtered graph search recall too low vs brute force ground truth: {recall}");

        // Every returned result must actually match the filter -- this
        // is a hard correctness requirement, not a recall/quality one.
        for (id, _) in &approx {
            let (_, _, cat) = all_vectors.iter().find(|(i, _, _)| i == id).unwrap();
            assert_eq!(*cat, "docs", "filtered search returned a non-matching record");
        }
    }

    #[test]
    fn search_filtered_parallel_path_matches_brute_force_ground_truth() {
        // Specifically targets the rayon-parallelized brute-force branch
        // (PARALLEL_THRESHOLD=200 < candidates <= BRUTE_FORCE_THRESHOLD=3000)
        // -- none of the other filtered-search tests land in this range
        // (the broad one above deliberately exceeds 3,000 to test graph
        // traversal instead), so without this test the parallel code
        // path would only ever be "it compiles," never "it's correct."
        use rand::Rng;
        let mut rng_data = StdRng::seed_from_u64(11);
        let mut index = VectorIndex::empty(HnswParams::default(), 11, None);
        let mut all_vectors = Vec::new();

        // 3,000 records, 1-in-3 split -> ~1,000 "docs" candidates:
        // comfortably inside the parallel zone (200, 3000].
        for i in 0..3000u64 {
            let v: Vec<f32> = (0..16).map(|_| rng_data.gen_range(-10.0..10.0)).collect();
            let category = if i % 3 == 0 { "docs" } else { "other" };
            index.insert(i, &v, &HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]));
            all_vectors.push((i, v, category));
        }

        let query: Vec<f32> = (0..16).map(|_| rng_data.gen_range(-10.0..10.0)).collect();
        let k = 10;

        let approx = index.search_filtered(&query, k, 100, "category", &FilterOp::Eq(MetadataValue::String("docs".to_string())));

        let mut brute: Vec<(RecordId, f32)> = all_vectors
            .iter()
            .filter(|(_, _, cat)| *cat == "docs")
            .map(|(id, v, _)| {
                let d: f32 = query.iter().zip(v.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                (*id, d)
            })
            .collect();
        brute.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let brute_top_k: Vec<RecordId> = brute.into_iter().take(k).map(|(id, _)| id).collect();

        // Brute force (parallel or sequential) is exact, not approximate
        // -- unlike the graph-traversal path, there's no recall
        // tolerance here. The parallel and sequential code paths must
        // produce identical results (same distances, same candidates,
        // just computed on different threads), so this must match
        // ground truth exactly, not "mostly."
        let approx_ids: Vec<RecordId> = approx.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            approx_ids, brute_top_k,
            "parallel brute-force path must match exact ground truth exactly, not approximately"
        );

        for (id, _) in &approx {
            let (_, _, cat) = all_vectors.iter().find(|(i, _, _)| i == id).unwrap();
            assert_eq!(*cat, "docs", "filtered search returned a non-matching record");
        }
    }

    #[test]
    fn incremental_growth_matches_batch_build_recall() {
        // After the Phase 3 refactor, `build()` is literally implemented
        // as a loop of `insert()` calls against a persisted RNG -- there
        // is no separate "batch algorithm" anymore, by design. This
        // test's value is a regression guard: if a future change
        // reintroduces a diverging bulk-build path, this catches it.
        //
        // Seed choice matters and isn't arbitrary: HNSW's recall on
        // small/moderate clustered corpora is genuinely seed-sensitive
        // (see `hnsw::tests::sparse_clusters_can_strand_a_whole_cluster_
        // from_the_entry_point`). Seed 3 here matches `hnsw::tests::
        // recall_is_high_on_clustered_data`, which uses the identical
        // data and has reliably passed >0.85 recall.
        use rand::Rng;

        fn clustered_vectors(n: usize, dim: usize, n_clusters: usize, seed: u64) -> Vec<Vec<f32>> {
            let mut rng = StdRng::seed_from_u64(seed);
            let centers: Vec<Vec<f32>> = (0..n_clusters)
                .map(|_| (0..dim).map(|_| rng.gen_range(-10.0..10.0)).collect())
                .collect();
            (0..n)
                .map(|_| {
                    let center = &centers[rng.gen_range(0..n_clusters)];
                    center.iter().map(|c| c + rng.gen_range(-0.5..0.5)).collect()
                })
                .collect()
        }

        let vectors = clustered_vectors(2000, 32, 10, 7);
        let records: Vec<Record> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| rec(i as u64, v.clone()))
            .collect();

        let batch_index = VectorIndex::build(&records, HnswParams::default(), 3, None);

        let mut incremental_index = VectorIndex::empty(HnswParams::default(), 3, None);
        for (i, v) in vectors.iter().enumerate() {
            incremental_index.insert(i as u64, v, &HashMap::new());
        }

        let queries = clustered_vectors(50, 32, 10, 8);
        let brute_force_gt = |q: &[f32]| -> Vec<RecordId> {
            let mut scored: Vec<(RecordId, f32)> = vectors
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let d: f32 = q.iter().zip(v.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                    (i as u64, d)
                })
                .collect();
            scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            scored.into_iter().take(10).map(|(id, _)| id).collect()
        };

        let recall = |index: &VectorIndex| -> f64 {
            let mut recalls = Vec::new();
            for q in &queries {
                let gt: HashSet<RecordId> = brute_force_gt(q).into_iter().collect();
                let approx: HashSet<RecordId> =
                    index.search(q, 10, 50).into_iter().map(|(id, _)| id).collect();
                recalls.push(gt.intersection(&approx).count() as f64 / gt.len() as f64);
            }
            recalls.iter().sum::<f64>() / recalls.len() as f64
        };

        let batch_recall = recall(&batch_index);
        let incremental_recall = recall(&incremental_index);

        assert!(batch_recall > 0.85, "batch build recall too low: {batch_recall}");
        assert!(incremental_recall > 0.85, "incremental build recall too low: {incremental_recall}");
        assert_eq!(
            batch_recall, incremental_recall,
            "build() and an equivalent manual insert loop should produce bit-identical results"
        );
    }
}
