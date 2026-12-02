//! CPU-only replay of a native routing trace against one expert cache shared by all layers.
//! No model or GPU access. Trace format per line: `layer n_ids id0 id1 ...`.
//!
//! For each cache size the report gives the hit rate of plain LRU, of a fixed set of the most used
//! experts, and of Belady's rule (evict the entry used farthest in the future), which is the best
//! any eviction policy can reach on that trace. Only single-token decode lookups are replayed:
//! lines whose id count equals the model's experts-per-token.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap},
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

const MAX_FILE: u64 = 256 * 1024 * 1024;
const MAX_LINE: usize = 65536;
const MAX_SIZES: usize = 64;

#[derive(Clone, Debug)]
pub struct Options {
    /// Routed experts per layer.
    pub expert_count: usize,
    /// Experts selected per token (lines with another id count are skipped as batch lookups).
    pub expert_used: usize,
    /// Cache sizes to replay, in expert slots shared by all layers.
    pub slots: Vec<usize>,
    /// Bytes of one expert across its tensors, to report sizes and miss traffic in bytes.
    pub expert_bytes: Option<u64>,
}

struct Trace {
    /// One key per expert use, in order: `layer_index * expert_count + expert`.
    uses: Vec<u32>,
    layers: usize,
    decode_lines: u64,
    skipped_lines: u64,
    repeat_uses: u64,
    repeat_base: u64,
}

fn parse<R: BufRead>(mut reader: R, options: &Options) -> Result<Trace> {
    let mut layer_index = BTreeMap::<u64, usize>::new();
    let mut previous = HashMap::<usize, BTreeSet<u32>>::new();
    let mut trace = Trace {
        uses: Vec::new(),
        layers: 0,
        decode_lines: 0,
        skipped_lines: 0,
        repeat_uses: 0,
        repeat_base: 0,
    };
    let mut line = String::new();
    let mut number = 0usize;
    loop {
        line.clear();
        let size = reader.read_line(&mut line)?;
        if size == 0 {
            break;
        }
        number += 1;
        ensure!(
            size <= MAX_LINE,
            "line {number}: longer than {MAX_LINE} bytes"
        );
        let mut words = line.split_ascii_whitespace();
        let Some(first) = words.next() else {
            continue;
        };
        let layer = first
            .parse::<u64>()
            .with_context(|| format!("line {number}: invalid layer"))?;
        let n = words
            .next()
            .with_context(|| format!("line {number}: missing count"))?
            .parse::<usize>()
            .with_context(|| format!("line {number}: invalid count"))?;
        if n != options.expert_used {
            trace.skipped_lines += 1;
            continue;
        }
        let next_index = layer_index.len();
        let index = *layer_index.entry(layer).or_insert(next_index);
        ensure!(
            (index as u64 + 1) * options.expert_count as u64 <= u32::MAX as u64,
            "line {number}: too many layers for this expert count"
        );
        let mut ids = BTreeSet::new();
        for _ in 0..n {
            let expert = words
                .next()
                .with_context(|| format!("line {number}: missing expert"))?
                .parse::<usize>()
                .with_context(|| format!("line {number}: invalid expert"))?;
            ensure!(
                expert < options.expert_count,
                "line {number}: expert outside configured range"
            );
            ids.insert((index * options.expert_count + expert) as u32);
        }
        if let Some(prev) = previous.get(&index) {
            trace.repeat_uses += ids.intersection(prev).count() as u64;
            trace.repeat_base += ids.len() as u64;
        }
        trace.uses.extend(ids.iter().copied());
        previous.insert(index, ids);
        trace.decode_lines += 1;
    }
    trace.layers = layer_index.len();
    ensure!(
        !trace.uses.is_empty(),
        "no decode lookups with {} ids per line in the trace",
        options.expert_used
    );
    Ok(trace)
}

fn lru_hits(uses: &[u32], slots: usize) -> u64 {
    let mut last = HashMap::<u32, usize>::new();
    let mut order = BTreeSet::<(usize, u32)>::new();
    let mut hits = 0;
    for (t, &key) in uses.iter().enumerate() {
        if let Some(prev) = last.insert(key, t) {
            order.remove(&(prev, key));
            hits += 1;
        } else if order.len() >= slots {
            if let Some(&oldest) = order.iter().next() {
                order.remove(&oldest);
                last.remove(&oldest.1);
            }
        }
        order.insert((t, key));
    }
    hits
}

fn belady_hits(uses: &[u32], slots: usize) -> u64 {
    let mut next = vec![usize::MAX; uses.len()];
    let mut seen = HashMap::<u32, usize>::new();
    for (t, &key) in uses.iter().enumerate().rev() {
        if let Some(&later) = seen.get(&key) {
            next[t] = later;
        }
        seen.insert(key, t);
    }
    // cached key -> its next use; the heap holds (next use, key) and is cleaned lazily
    let mut cached = HashMap::<u32, usize>::new();
    let mut heap = BinaryHeap::<(usize, u32)>::new();
    let mut hits = 0;
    for (t, &key) in uses.iter().enumerate() {
        if cached.contains_key(&key) {
            hits += 1;
        } else if cached.len() >= slots {
            while let Some((when, victim)) = heap.pop() {
                if cached.get(&victim) == Some(&when) {
                    cached.remove(&victim);
                    break;
                }
            }
        }
        cached.insert(key, next[t]);
        heap.push((next[t], key));
    }
    hits
}

pub fn analyse(path: &Path, options: &Options) -> Result<Value> {
    let file = File::open(path).context("cannot open routing trace")?;
    ensure!(file.metadata()?.len() <= MAX_FILE, "trace exceeds 256MiB");
    analyse_reader(BufReader::new(file), options)
}

fn analyse_reader<R: BufRead>(reader: R, options: &Options) -> Result<Value> {
    ensure!(
        (1..=65536).contains(&options.expert_count),
        "experts must be 1..=65536"
    );
    ensure!(
        (1..=options.expert_count).contains(&options.expert_used),
        "experts per token must be 1..=experts"
    );
    ensure!(
        (1..=MAX_SIZES).contains(&options.slots.len()),
        "give 1..={MAX_SIZES} cache sizes"
    );
    ensure!(
        options.slots.iter().all(|s| *s >= options.expert_used),
        "every cache size must hold at least one token's experts"
    );
    let trace = parse(reader, options)?;
    let total = trace.uses.len() as u64;
    let tokens = trace.decode_lines as f64 / trace.layers.max(1) as f64;

    let mut counts = HashMap::<u32, u64>::new();
    for key in &trace.uses {
        *counts.entry(*key).or_default() += 1;
    }
    let mut by_count: Vec<u64> = counts.values().copied().collect();
    by_count.sort_unstable_by(|a, b| b.cmp(a));
    let prefix: Vec<u64> = by_count
        .iter()
        .scan(0u64, |acc, c| {
            *acc += c;
            Some(*acc)
        })
        .collect();
    let bytes = |experts: u64| options.expert_bytes.map(|b| experts * b);
    let concentration: Vec<Value> = [50u64, 80, 90, 95, 99]
        .iter()
        .map(|percent| {
            let need = (total * percent).div_ceil(100);
            let experts = prefix.partition_point(|covered| *covered < need) as u64 + 1;
            json!({"share_of_uses_percent": percent, "hottest_experts": experts, "bytes": bytes(experts)})
        })
        .collect();

    let curve: Vec<Value> = options
        .slots
        .iter()
        .map(|&slots| {
            let lru = lru_hits(&trace.uses, slots);
            let best = belady_hits(&trace.uses, slots);
            let fixed = prefix
                .get(slots.min(prefix.len()).saturating_sub(1))
                .copied()
                .unwrap_or(0);
            let rate = |hits: u64| hits as f64 / total as f64;
            let miss_bytes_per_token = |hits: u64| {
                options
                    .expert_bytes
                    .map(|b| (total - hits) as f64 * b as f64 / tokens.max(1.0))
            };
            json!({
                "slots": slots,
                "bytes": bytes(slots as u64),
                "lru_hit_rate": rate(lru),
                "best_possible_hit_rate": rate(best),
                "fixed_hottest_set_coverage": rate(fixed),
                "lru_miss_bytes_per_token": miss_bytes_per_token(lru),
                "best_possible_miss_bytes_per_token": miss_bytes_per_token(best),
            })
        })
        .collect();

    Ok(json!({
        "schema": "twarok.cache_curve.v1",
        "note": "Decode lookups only. One cache shared by all layers. The fixed hottest set is chosen with hindsight and starts loaded; LRU and best-possible start empty.",
        "layers": trace.layers,
        "decode_lookups": trace.decode_lines,
        "skipped_batch_lookups": trace.skipped_lines,
        "tokens_estimate": tokens,
        "expert_uses": total,
        "distinct_experts_used": counts.len(),
        "distinct_experts_bytes": bytes(counts.len() as u64),
        "same_expert_as_previous_token_rate": if trace.repeat_base > 0 {
            json!(trace.repeat_uses as f64 / trace.repeat_base as f64)
        } else {
            Value::Null
        },
        "use_concentration": concentration,
        "cache_curve": curve,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn run(text: &str, experts: usize, used: usize, slots: &[usize]) -> Result<Value> {
        analyse_reader(
            Cursor::new(text),
            &Options {
                expert_count: experts,
                expert_used: used,
                slots: slots.to_vec(),
                expert_bytes: Some(100),
            },
        )
    }

    #[test]
    fn lru_and_belady_match_hand_worked_sequence() {
        // a b c a b c with two slots: LRU never hits, Belady keeps a then c and hits twice
        let uses = [0u32, 1, 2, 0, 1, 2];
        assert_eq!(lru_hits(&uses, 2), 0);
        assert_eq!(belady_hits(&uses, 2), 2);
        assert_eq!(lru_hits(&uses, 3), 3);
        assert_eq!(belady_hits(&uses, 3), 3);
        // a a b a with one slot
        assert_eq!(lru_hits(&[5, 5, 6, 5], 1), 1);
        assert_eq!(belady_hits(&[5, 5, 6, 5], 1), 1);
    }

    #[test]
    fn layers_do_not_share_expert_ids_and_batches_are_skipped() {
        // two layers, one expert per token; a 2-id line is a batch lookup and is skipped
        let r = run("0 1 3\n7 1 3\n0 2 1 2\n0 1 3\n7 1 3\n", 8, 1, &[1, 2]).unwrap();
        assert_eq!(r["layers"], 2);
        assert_eq!(r["decode_lookups"], 4);
        assert_eq!(r["skipped_batch_lookups"], 1);
        assert_eq!(r["distinct_experts_used"], 2);
        assert_eq!(r["tokens_estimate"], 2.0);
        assert_eq!(r["same_expert_as_previous_token_rate"], 1.0);
        // one slot: the two layers evict each other; two slots: both second uses hit
        assert_eq!(r["cache_curve"][0]["lru_hit_rate"], 0.0);
        assert_eq!(r["cache_curve"][1]["lru_hit_rate"], 0.5);
        assert_eq!(r["cache_curve"][1]["best_possible_hit_rate"], 0.5);
        assert_eq!(r["cache_curve"][1]["fixed_hottest_set_coverage"], 1.0);
        assert_eq!(r["cache_curve"][1]["bytes"], 200);
        // two misses over two tokens, 100 bytes each
        assert_eq!(r["cache_curve"][1]["lru_miss_bytes_per_token"], 100.0);
    }

    #[test]
    fn concentration_counts_hottest_experts() {
        // expert 0 is used 8 times, experts 1 and 2 once each
        let mut text = String::new();
        for _ in 0..8 {
            text.push_str("0 1 0\n");
        }
        text.push_str("0 1 1\n0 1 2\n");
        let r = run(&text, 4, 1, &[1]).unwrap();
        assert_eq!(r["use_concentration"][0]["share_of_uses_percent"], 50);
        assert_eq!(r["use_concentration"][0]["hottest_experts"], 1);
        assert_eq!(r["use_concentration"][1]["hottest_experts"], 1); // 80%
        assert_eq!(r["use_concentration"][2]["hottest_experts"], 2); // 90%
        assert_eq!(r["use_concentration"][4]["hottest_experts"], 3); // 99%
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(run("", 8, 1, &[1]).is_err());
        assert!(run("0 2 1 2\n", 8, 1, &[1]).is_err()); // only batch lines
        assert!(run("0 1 8\n", 8, 1, &[1]).is_err()); // expert out of range
        assert!(run("0 1 x\n", 8, 1, &[1]).is_err());
        assert!(run("0 1 1\n", 8, 2, &[1]).is_err()); // cache smaller than one token
        assert!(run("0 1 1\n", 8, 1, &[]).is_err());
        assert!(run("0 1 1\n", 8, 9, &[9]).is_err());
    }
}
