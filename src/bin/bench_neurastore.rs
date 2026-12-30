//! Benchmarks NeuraStore's own engine (WAL + memtable + HNSW index) on
//! the same texmex SIFT dataset (.fvecs/.ivecs) and the same methodology
//! -- insert throughput, index build time, unfiltered query latency
//! percentiles, recall@k -- as `bench/scripts/bench_pgvector.py` and
//! `bench_milvus.py`, so the three sets of numbers are directly
//! comparable in `bench/README.md`.
//!
//! Also runs a Phase 3 check: builds the index from most of the corpus,
//! then streams the remainder in one record at a time via `Engine::put`
//! (the incremental path, post-build -- no second `build_index()` call),
//! and re-measures recall/latency against the full, now-complete corpus.
//! This is the real-data counterpart to `vector_index::tests::
//! incremental_growth_matches_batch_build_recall`, which proves the same
//! claim on synthetic clustered data.
//!
//! And a Phase 4 check: measures the "filter tax" (filtered vs.
//! unfiltered query latency, `WHERE category=X`) using the same
//! randomized-order + warm-up methodology as `bench_pgvector.py` /
//! `bench_milvus.py`, so the number is directly comparable to the
//! Phase 0 baseline (pgvector ~2.6x, Milvus ~1.1x) instead of being
//! measured under different conditions.
//!
//! Usage (after `python bench/scripts/prepare_dataset.py --mode siftsmall`
//! has downloaded and extracted the corpus on the machine running this):
//!
//!   cargo run --release --bin bench_neurastore -- bench/data/siftsmall 10 40

use neurastore::hnsw::{DistanceMetric, HnswParams};
use neurastore::record::MetadataValue;
use neurastore::vector_index::FilterOp;
use neurastore::Engine;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn read_fvecs(path: &Path) -> Vec<Vec<f32>> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {path:?}: {e}"));
    let mut vectors = Vec::new();
    let mut i = 0;
    while i + 4 <= bytes.len() {
        let dim = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        i += 4;
        let mut v = Vec::with_capacity(dim);
        for d in 0..dim {
            let start = i + d * 4;
            v.push(f32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()));
        }
        i += dim * 4;
        vectors.push(v);
    }
    vectors
}

fn read_ivecs(path: &Path) -> Vec<Vec<i64>> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {path:?}: {e}"));
    let mut vectors = Vec::new();
    let mut i = 0;
    while i + 4 <= bytes.len() {
        let dim = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        i += 4;
        let mut v = Vec::with_capacity(dim);
        for d in 0..dim {
            let start = i + d * 4;
            v.push(i32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()) as i64);
        }
        i += dim * 4;
        vectors.push(v);
    }
    vectors
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn print_latency_summary(label: &str, mut samples_ms: Vec<f64>) {
    samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples_ms.len();
    let mean = samples_ms.iter().sum::<f64>() / n as f64;
    let max = samples_ms.last().copied().unwrap_or(0.0);
    println!(
        "{label}: n={n} mean={mean:.3}ms p50={:.3}ms p95={:.3}ms p99={:.3}ms max={max:.3}ms",
        percentile(&samples_ms, 50.0),
        percentile(&samples_ms, 95.0),
        percentile(&samples_ms, 99.0),
    );
}

fn recall_at_k(retrieved: &[u64], ground_truth: &[i64], k: usize) -> f64 {
    let gt: std::collections::HashSet<i64> = ground_truth.iter().take(k).copied().collect();
    if gt.is_empty() {
        return 0.0;
    }
    let hits = retrieved.iter().take(k).filter(|id| gt.contains(&(**id as i64))).count();
    hits as f64 / gt.len() as f64
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let data_dir = args.get(1).cloned().unwrap_or_else(|| "bench/data/siftsmall".to_string());
    let k: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let ef_search: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(40);
    // Number of distinct filter values (categories). Default 4 matches
    // bench_pgvector.py / bench_milvus.py exactly, for direct comparison.
    // A higher value simulates a more selective, more realistic filter
    // (e.g. --cardinality 100 means each filter matches ~1% of the
    // corpus instead of ~25%) -- useful for checking whether the filter
    // tax is a selectivity artifact rather than a fixed cost. See
    // bench/README.md's Phase 4 section for why this matters.
    let cardinality: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
    // Filtered-search graph-traversal visit budget, overriding the
    // engine's default (20,000 -- see vector_index.rs's
    // MAX_FILTERED_VISITS). Added specifically to test a real, open
    // hypothesis from the 1M-scale investigation: whether that fixed
    // cap, tuned against a 10K-scale baseline, is itself a contributing
    // factor to the filter-tax regression at much larger scale,
    // separate from the already-confirmed ef_search effect. See
    // HISTORY.md's scale-testing section.
    let max_visits: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(20_000);
    let brute_force_threshold: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(3_000);
    // Arg 7: pass the literal word "partition" to partition the index on
    // the "category" field (PARTITIONING_DESIGN.md). Off by default.
    let use_partition = args.get(7).map(|s| s == "partition").unwrap_or(false);
    // Arg 9 (optional, "m:ef_construction", e.g. 16:128): HNSW parameters for
    // the partition sub-graphs only.
    let partition_hnsw: Option<(usize, usize)> = args.get(9).and_then(|s| {
        let mut it = s.split(':');
        Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
    });

    let dir = Path::new(&data_dir);
    // The file prefix matches the directory's own basename -- this is
    // how prepare_dataset.py lays things out for every SIFT-family
    // dataset (bench/data/siftsmall/siftsmall_base.fvecs,
    // bench/data/sift/sift_base.fvecs for the 1M corpus). Previously
    // hardcoded to "siftsmall" specifically, which meant this binary
    // would silently fail to find sift1m's files (actual prefix "sift",
    // not "sift1m" or "siftsmall") -- caught before handing off
    // sift1m instructions to anyone, not after.
    let prefix = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("siftsmall")
        .to_string();
    let base_path = dir.join(format!("{prefix}_base.fvecs"));
    let query_path = dir.join(format!("{prefix}_query.fvecs"));
    let gt_path = dir.join(format!("{prefix}_groundtruth.ivecs"));

    for p in [&base_path, &query_path, &gt_path] {
        if !p.exists() {
            eprintln!("Missing dataset file: {p:?}");
            eprintln!("Run `python bench/scripts/prepare_dataset.py --mode siftsmall` (or --mode sift1m) first.");
            std::process::exit(1);
        }
    }

    println!("Reading dataset from {data_dir}...");
    let base = read_fvecs(&base_path);
    let queries = read_fvecs(&query_path);
    let ground_truth = read_ivecs(&gt_path);
    let dim = base[0].len();
    println!("Dataset: {} base vectors, dim={dim}, {} queries", base.len(), queries.len());
    println!("Filter cardinality: {cardinality} categories (~{:.1}% selectivity per filter)", 100.0 / cardinality as f64);

    // Categories synthesized the same way bench_pgvector.py / bench_milvus.py
    // do -- texmex has no metadata, so this exists purely to enable
    // filtered-query benchmarking against the same corpus (Phase 4).
    let categories: Vec<String> = (0..cardinality).map(|i| format!("cat{i}")).collect();

    // Split the corpus: build the index from the first 80%, hold back
    // the last 20% to stream in AFTER build_index() -- proving the
    // Phase 3 claim (incremental growth, no rebuild) on the real corpus,
    // not just synthetic test data.
    let split = (base.len() as f64 * 0.8) as usize;
    let (initial, streamed) = base.split_at(split);
    println!("Splitting corpus: {} initial (batch-built), {} streamed incrementally after", initial.len(), streamed.len());

    let tmp_dir = std::env::temp_dir().join(format!("neurastore_bench_{}", std::process::id()));
    let mut engine = Engine::open(&tmp_dir).expect("failed to open engine");

    println!("Inserting initial {}% (batched -- one WAL fsync, see Wal::append_batch docs)...", ((split as f64 / base.len() as f64) * 100.0).round());
    let insert_start = Instant::now();
    let entries: Vec<(u64, Vec<f32>, HashMap<String, MetadataValue>)> = initial
        .iter()
        .enumerate()
        .map(|(i, vector)| {
            let category = &categories[i % categories.len()];
            (i as u64, vector.clone(), HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]))
        })
        .collect();
    engine.put_batch(entries).expect("batch insert failed");
    let insert_elapsed = insert_start.elapsed().as_secs_f64();
    let throughput = initial.len() as f64 / insert_elapsed;
    println!("NeuraStore insert throughput: {throughput:.1} vectors/sec");

    println!("Building HNSW index from the initial {}%...", ((split as f64 / base.len() as f64) * 100.0).round());
    let build_start = Instant::now();
    if use_partition {
        engine.set_partition_key("category", cardinality.max(16));
        println!("Partitioning ENABLED on field 'category' (cap {})", cardinality.max(16));
        if let Some((m, efc)) = partition_hnsw {
            engine.set_partition_hnsw(m, efc);
            println!("Partition sub-graph params: m={m}, ef_construction={efc}");
        }
    }
    engine.build_index_with_params(HnswParams { m: 16, m_max0: 32, ef_construction: 64, metric: DistanceMetric::L2 }, 42);
    let build_elapsed = build_start.elapsed().as_secs_f64();
    println!("NeuraStore HNSW build time: {build_elapsed:.2}s");

    // Warm-up pass, matching the methodology fix applied to the Python
    // benchmarks after the pgvector/Milvus cold-start confound was found.
    for q in queries.iter().take(20.min(queries.len())) {
        engine.search_knn(q, k, ef_search);
    }

    let run_queries = |engine: &Engine, label: &str| -> f64 {
        let mut latencies = Vec::with_capacity(queries.len());
        let mut recalls = Vec::with_capacity(queries.len());
        for (i, q) in queries.iter().enumerate() {
            let start = Instant::now();
            let results = engine.search_knn(q, k, ef_search).unwrap_or_default();
            latencies.push(start.elapsed().as_secs_f64() * 1000.0);
            let ids: Vec<u64> = results.iter().map(|(id, _)| *id).collect();
            recalls.push(recall_at_k(&ids, &ground_truth[i], k));
        }
        print_latency_summary(&format!("NeuraStore unfiltered query latency ({label})"), latencies);
        let avg_recall: f64 = recalls.iter().sum::<f64>() / recalls.len() as f64;
        println!("NeuraStore unfiltered recall@{k} ({label}): {avg_recall:.3}");
        avg_recall
    };

    println!("\n--- Querying at {}% corpus (pre-growth) ---", ((split as f64 / base.len() as f64) * 100.0).round());
    println!("(Recall here is expected to be somewhat lower than the final number --");
    println!(" ground truth includes neighbors from the held-back {} records, which haven't", streamed.len());
    println!(" been streamed in yet. That's expected, not a regression.)");
    let pre_growth_recall = run_queries(&engine, "80% corpus, pre-growth");

    println!("\n--- Streaming remaining {} records incrementally (post-build, no rebuild) ---", streamed.len());
    let stream_start = Instant::now();
    let mut stream_latencies = Vec::with_capacity(streamed.len());
    for (offset, vector) in streamed.iter().enumerate() {
        let id = (split + offset) as u64;
        let category = &categories[id as usize % categories.len()];
        let t0 = Instant::now();
        engine
            .put(id, vector.clone(), HashMap::from([("category".to_string(), MetadataValue::String(category.to_string()))]))
            .expect("streaming insert failed");
        stream_latencies.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let stream_elapsed = stream_start.elapsed().as_secs_f64();
    println!(
        "Streamed {} records in {:.2}s ({:.1} vec/sec incremental-insert-into-live-index throughput)",
        streamed.len(),
        stream_elapsed,
        streamed.len() as f64 / stream_elapsed
    );
    print_latency_summary("Per-record incremental insert latency", stream_latencies);

    println!("\n--- Querying at 100% corpus (post-growth, index was never rebuilt) ---");
    let post_growth_recall = run_queries(&engine, "100% corpus, post-growth");

    println!("\n--- Phase 3 claim check ---");
    println!("Pre-growth recall (80%, informational):  {pre_growth_recall:.3}");
    println!("Post-growth recall (100%, no rebuild):    {post_growth_recall:.3}");
    if post_growth_recall + 0.05 >= pre_growth_recall {
        println!("OK: recall did not degrade after incremental growth without a rebuild.");
    } else {
        println!("WARNING: recall dropped after incremental growth -- investigate before trusting this index shape for production use.");
    }

    // --- Phase 4: filter tax, measured the same way as the pgvector/
    // Milvus baseline (bench_pgvector.py / bench_milvus.py) -- randomized
    // order between filtered/unfiltered, warm-up before each, so this is
    // a genuinely apples-to-apples comparison to bench/README.md's
    // Phase 0 numbers (pgvector ~2.6x tax, Milvus ~1.1x tax), not just
    // two numbers computed under different conditions.
    println!("\n--- Phase 4: filter tax (WHERE category=X), full corpus ---");
    println!("Filtered-search visit budget (max_visits): {max_visits}");
    println!("Brute-force fast-path threshold: {brute_force_threshold} candidates (default: 3,000)");

    let run_unfiltered = |engine: &Engine| -> Vec<f64> {
        let mut latencies = Vec::with_capacity(queries.len());
        for q in &queries {
            let start = Instant::now();
            engine.search_knn(q, k, ef_search);
            latencies.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        latencies
    };
    let run_filtered = |engine: &Engine| -> Vec<f64> {
        let mut latencies = Vec::with_capacity(queries.len());
        for (i, q) in queries.iter().enumerate() {
            let category = &categories[i % categories.len()];
            let start = Instant::now();
            engine.search_knn_filtered_with_max_visits_and_threshold(q, k, ef_search, "category", &FilterOp::Eq(MetadataValue::String(category.clone())), max_visits, brute_force_threshold);
            latencies.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        latencies
    };

    // Warm up both paths before measuring either.
    for q in queries.iter().take(20.min(queries.len())) {
        engine.search_knn(q, k, ef_search);
        engine.search_knn_filtered_with_max_visits_and_threshold(q, k, ef_search, "category", &FilterOp::Eq(MetadataValue::String(categories[0].clone())), max_visits, brute_force_threshold);
    }

    let order_flip = std::process::id() % 2 == 0; // simple, dependency-free randomization
    println!("Running in order: {} (varied per run to rule out ordering bias)", if order_flip { "filtered, unfiltered" } else { "unfiltered, filtered" });

    let (unfiltered_latencies, filtered_latencies) = if order_flip {
        let f = run_filtered(&engine);
        let u = run_unfiltered(&engine);
        (u, f)
    } else {
        let u = run_unfiltered(&engine);
        let f = run_filtered(&engine);
        (u, f)
    };

    print_latency_summary("NeuraStore unfiltered query latency (filter-tax comparison)", unfiltered_latencies.clone());
    print_latency_summary("NeuraStore filtered (category=X) query latency", filtered_latencies.clone());

    let median = |v: &[f64]| -> f64 {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        percentile(&s, 50.0)
    };
    let unfiltered_p50 = median(&unfiltered_latencies);
    let filtered_p50 = median(&filtered_latencies);
    let tax = filtered_p50 / unfiltered_p50;
    println!("\nFilter tax (filtered p50 / unfiltered p50): {tax:.2}x");
    println!("Baseline comparison -- pgvector: ~2.6x, Milvus: ~1.1x (bench/README.md)");
    if tax < 1.5 {
        println!("Target met: filter tax is well below pgvector's overfetch-then-filter penalty.");
    } else if tax < 2.6 {
        println!("Better than pgvector's tax, but not yet at Milvus-level near-parity -- room to tune ef_search/thresholds.");
    } else {
        println!("Filter tax is not yet beating the baseline -- investigate before claiming this as a win.");
    }

    // --- Filtered recall: is the filtered path actually CORRECT at this
    // scale, not just fast? Exact ground truth by brute force over the
    // records that carry the queried category (record id i has category
    // i % cardinality), compared to what the engine returned. Run on a
    // sample, outside every timed section.
    let filtered_sample = 200.min(queries.len());
    let filtered_truth: Vec<std::collections::HashSet<u64>> = queries
        .iter()
        .take(filtered_sample)
        .enumerate()
        .map(|(i, q)| {
            let cat_idx = i % categories.len();
            let mut scored: Vec<(f32, u64)> = (0..base.len())
                .filter(|id| id % categories.len() == cat_idx)
                .map(|id| {
                    let d: f32 = base[id].iter().zip(q.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                    (d, id as u64)
                })
                .collect();
            scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            scored.iter().take(k).map(|(_, id)| *id).collect()
        })
        .collect();
    let filtered_recall_at = |ef: usize| -> f64 {
        let mut total = 0.0f64;
        for (i, q) in queries.iter().take(filtered_sample).enumerate() {
            let cat_idx = i % categories.len();
            let got = engine
                .search_knn_filtered_with_max_visits_and_threshold(q, k, ef, "category", &FilterOp::Eq(MetadataValue::String(categories[cat_idx].clone())), max_visits, brute_force_threshold)
                .unwrap_or_default();
            let hits = got.iter().take(k).filter(|(id, _)| filtered_truth[i].contains(id)).count();
            total += hits as f64 / filtered_truth[i].len().max(1) as f64;
        }
        total / filtered_sample as f64
    };
    println!("\nFiltered recall@{k} vs exact filtered ground truth ({filtered_sample} sampled queries, ef_search={ef_search}): {:.3}", filtered_recall_at(ef_search));

    // --- Optional ef_search sweep (arg 8, comma-separated, e.g. 40,100,200)
    // on the SAME built index: the filtered path trades recall for latency
    // differently with and without partitioning (predicate traversal visits
    // ~4x more nodes at the same nominal ef), so comparing the two at one
    // ef_search is not apples-to-apples. A sweep gives a recall-vs-latency
    // curve per configuration without paying for another hour-long build.
    if let Some(list) = args.get(8) {
        println!("\n--- ef_search sweep (same index; 1000 queries timed per cell, {filtered_sample} for recall) ---");
        println!("{:>10} {:>16} {:>18} {:>18}", "ef_search", "filtered p50 ms", "unfiltered p50 ms", "filtered recall@k");
        for ef in list.split(',').filter_map(|x| x.trim().parse::<usize>().ok()) {
            let n = 1000.min(queries.len());
            // Separate passes (filtered, then unfiltered), same as the main
            // timed section: interleaving them alternates between the
            // partition graphs and the global graph on every query, which
            // thrashes the cache and penalised partitioning in the first sweep.
            let mut fl = Vec::with_capacity(n);
            let mut ul = Vec::with_capacity(n);
            for (i, q) in queries.iter().take(n).enumerate() {
                let cat = &categories[i % categories.len()];
                let t = Instant::now();
                engine.search_knn_filtered_with_max_visits_and_threshold(q, k, ef, "category", &FilterOp::Eq(MetadataValue::String(cat.clone())), max_visits, brute_force_threshold);
                fl.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            for q in queries.iter().take(n) {
                let t = Instant::now();
                engine.search_knn(q, k, ef);
                ul.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            fl.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ul.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("{:>10} {:>16.3} {:>18.3} {:>18.3}", ef, percentile(&fl, 50.0), percentile(&ul, 50.0), filtered_recall_at(ef));
        }
    }

    // --- Structural diagnostic: how much of the graph does a filtered
    // query actually visit, and how much of that is wasted on
    // non-matching nodes? Run as a SEPARATE pass, after the timed
    // latency measurements above, specifically so the Cell-increment
    // instrumentation overhead (small, but real) never touches the
    // numbers the filter tax itself is computed from. See
    // VectorIndex::search_filtered_with_stats's doc comment for the
    // full reasoning -- added after ef_search, max_visits, and per-node
    // hashing cost were each tested and either partially or fully ruled
    // out as explanations for the filter tax at 1M scale.
    println!("\n--- Structural diagnostic: graph-traversal visit/match stats ---");
    let mut visited_samples = Vec::with_capacity(queries.len());
    let mut hit_rate_samples = Vec::with_capacity(queries.len());
    let mut brute_force_path_count = 0usize;
    for (i, q) in queries.iter().enumerate() {
        let category = &categories[i % categories.len()];
        if let Some((_, stats)) = engine.search_knn_filtered_with_stats(
            q,
            k,
            ef_search,
            "category",
            &FilterOp::Eq(MetadataValue::String(category.clone())),
            max_visits,
            brute_force_threshold,
        ) {
            if stats.nodes_visited == 0 {
                brute_force_path_count += 1;
                continue;
            }
            visited_samples.push(stats.nodes_visited as f64);
            hit_rate_samples.push(stats.nodes_matched as f64 / stats.nodes_visited as f64);
        }
    }
    if brute_force_path_count > 0 {
        println!("{brute_force_path_count} of {} queries skipped graph traversal (brute force or partition routing; no visit stats there, excluded below)", queries.len());
    }
    if !visited_samples.is_empty() {
        visited_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        hit_rate_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean_visited: f64 = visited_samples.iter().sum::<f64>() / visited_samples.len() as f64;
        let mean_hit_rate: f64 = hit_rate_samples.iter().sum::<f64>() / hit_rate_samples.len() as f64;
        println!(
            "Nodes visited per filtered query: n={} mean={:.0} p50={:.0} p95={:.0} max={:.0} (visit budget: {max_visits})",
            visited_samples.len(),
            mean_visited,
            percentile(&visited_samples, 50.0),
            percentile(&visited_samples, 95.0),
            visited_samples.last().unwrap()
        );
        println!(
            "Hit rate (nodes_matched / nodes_visited) per query: mean={:.1}% p50={:.1}% (base filter selectivity: ~25%)",
            mean_hit_rate * 100.0,
            percentile(&hit_rate_samples, 50.0) * 100.0
        );
        let at_budget_count = visited_samples.iter().filter(|&&v| v >= max_visits as f64 * 0.95).count();
        println!(
            "Queries visiting >=95% of the {max_visits} visit budget: {at_budget_count}/{} ({:.1}%)",
            visited_samples.len(),
            at_budget_count as f64 / visited_samples.len() as f64 * 100.0
        );
        if mean_hit_rate * 100.0 < 15.0 {
            println!("Hit rate is well below the ~25% base selectivity -- real evidence the traversal is systematically wasting effort in non-matching regions of the graph (consistent with the Phase 2 cluster-stranding hypothesis).");
        } else if mean_hit_rate * 100.0 > 20.0 {
            println!("Hit rate is close to the ~25% base selectivity -- the traversal explores roughly randomly with respect to the filter; the tax looks like an inherent cost of needing more raw visits to accumulate enough matches, not a sign of the traversal getting lost.");
        } else {
            println!("Hit rate is somewhat below the ~25% base selectivity -- a real but partial effect, worth weighing alongside the visit-budget-saturation number above.");
        }
    }

    // Clean up the temp engine directory -- this binary is a benchmark
    // harness, not meant to leave durable state behind like a real run would.
    let _ = fs::remove_dir_all(&tmp_dir);
}
