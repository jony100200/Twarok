//! CPU-only native routing-trace diagnostics. No model or GPU access.
//! Format per line: layer n_ids id0 id1 ...
//! Segments are measured in callbacks for each layer, not token/request boundaries.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
};

const MAX_FILE: u64 = 32 * 1024 * 1024;
const MAX_LINES: usize = 1_000_000;
const MAX_LINE: usize = 8192;
const MAX_LAYERS: usize = 4096;

#[derive(Clone, Copy)]
pub struct Options {
    pub expert_count: usize,
    pub cache_entries: usize,
    pub segment_lookups: usize,
}

impl Options {
    fn check(self) -> Result<()> {
        ensure!(
            (1..=65536).contains(&self.expert_count),
            "experts must be 1..=65536"
        );
        ensure!(
            (1..=self.expert_count).contains(&self.cache_entries),
            "cache entries must be 1..=experts"
        );
        ensure!(
            (1..=4096).contains(&self.segment_lookups),
            "segment must be 1..=4096"
        );
        Ok(())
    }
}

#[derive(Default)]
struct Layer {
    calls: u64,
    accesses: u64,
    prev_hits: u64,
    prev_accesses: u64,
    previous: Vec<u16>,
    segment_calls: usize,
    counts: BTreeMap<u16, u64>,
    oracle_hits: u64,
    segments: u64,
}

impl Layer {
    fn feed(&mut self, ids: &mut Vec<u16>, options: Options, frequency: &mut Vec<u64>) {
        self.calls += 1;
        self.accesses += ids.len() as u64;
        if self.calls > 1 {
            self.prev_hits += ids
                .iter()
                .filter(|id| self.previous.binary_search(id).is_ok())
                .count() as u64;
            self.prev_accesses += ids.len() as u64;
        }
        for &id in ids.iter() {
            *self.counts.entry(id).or_default() += 1;
        }
        // Reuse both allocations: the old callback storage becomes the next scratch buffer.
        std::mem::swap(&mut self.previous, ids);
        self.segment_calls += 1;
        if self.segment_calls == options.segment_lookups {
            self.finish(options.cache_entries, frequency);
        }
    }

    fn finish(&mut self, cache: usize, frequency: &mut Vec<u64>) {
        if self.segment_calls == 0 {
            return;
        }
        // Hindsight-only fixed set, not a deployable/causal cache.
        frequency.clear();
        frequency.extend(self.counts.values().copied());
        let keep = cache.min(frequency.len());
        // Only the sum of the largest frequencies matters, not their ordering.
        if keep < frequency.len() {
            frequency.select_nth_unstable_by(keep, |a, b| b.cmp(a));
        }
        self.oracle_hits += frequency[..keep].iter().sum::<u64>();
        self.counts.clear();
        self.segment_calls = 0;
        self.segments += 1;
    }
}

fn fraction(n: u64, d: u64) -> Option<f64> {
    (d > 0).then(|| n as f64 / d as f64)
}

pub fn analyse(path: &Path, options: Options) -> Result<Value> {
    options.check()?;
    let file = File::open(path).context("cannot open routing trace")?;
    ensure!(file.metadata()?.len() <= MAX_FILE, "trace exceeds 32MiB");
    analyse_reader(BufReader::new(file), options)
}

fn analyse_reader<R: BufRead>(mut reader: R, options: Options) -> Result<Value> {
    options.check()?;
    let mut layers = BTreeMap::<u64, Layer>::new();
    let mut lines = 0usize;
    let mut raw = 0u64;
    let mut unique = 0u64;
    let mut line = String::new();
    let mut selected = Vec::<u16>::new();
    let mut frequency = Vec::<u64>::new();
    let mut bytes_read = 0u64;
    loop {
        line.clear();
        // Cap each read before allocating; also enforce the total even for a growing file.
        let size = reader
            .by_ref()
            .take((MAX_LINE + 1) as u64)
            .read_line(&mut line)?;
        if size == 0 {
            break;
        }
        lines += 1;
        bytes_read += size as u64;
        ensure!(
            lines <= MAX_LINES && size <= MAX_LINE && bytes_read <= MAX_FILE,
            "trace line or file limit exceeded at {lines}"
        );
        let mut words = line.split_ascii_whitespace();
        let layer = words
            .next()
            .context("missing layer")?
            .parse::<u64>()
            .with_context(|| format!("line {lines}: invalid layer"))?;
        let n = words
            .next()
            .context("missing count")?
            .parse::<usize>()
            .with_context(|| format!("line {lines}: invalid count"))?;
        ensure!(
            (1..=4096).contains(&n),
            "line {lines}: invalid number of ids"
        );
        selected.clear();
        for _ in 0..n {
            let expert = words
                .next()
                .with_context(|| format!("line {lines}: missing expert"))?
                .parse::<usize>()
                .with_context(|| format!("line {lines}: invalid expert"))?;
            ensure!(
                expert < options.expert_count,
                "line {lines}: expert outside configured range"
            );
            selected.push(expert as u16);
        }
        ensure!(words.next().is_none(), "line {lines}: extra fields");
        selected.sort_unstable();
        selected.dedup();
        if !layers.contains_key(&layer) {
            ensure!(layers.len() < MAX_LAYERS, "too many layers");
        }
        raw += n as u64;
        unique += selected.len() as u64;
        layers
            .entry(layer)
            .or_default()
            .feed(&mut selected, options, &mut frequency);
    }
    ensure!(lines != 0, "empty trace");
    let mut per_layer = Vec::with_capacity(layers.len());
    let mut oracle_hits = 0;
    let mut prev_hits = 0;
    let mut prev_accesses = 0;
    let mut segments = 0;
    for (layer, stats) in &mut layers {
        stats.finish(options.cache_entries, &mut frequency);
        oracle_hits += stats.oracle_hits;
        prev_hits += stats.prev_hits;
        prev_accesses += stats.prev_accesses;
        segments += stats.segments;
        per_layer.push(json!({
            "layer": layer,
            "calls": stats.calls,
            "distinct_expert_accesses": stats.accesses,
            "hindsight_fixed_set_coverage": fraction(stats.oracle_hits, stats.accesses),
            "previous_callback_recall": fraction(stats.prev_hits, stats.prev_accesses),
            "segments": stats.segments,
        }));
    }
    Ok(json!({
        "schema": "twarok.routing_trace_diagnostic.v1",
        "experts": options.expert_count,
        "cache_entries_per_layer": options.cache_entries,
        "segment_callbacks": options.segment_lookups,
        "layer_count": layers.len(),
        "callback_count": lines,
        "selected_ids": raw,
        "distinct_within_callback_accesses": unique,
        "duplicates_removed_within_callbacks": raw - unique,
        "uniform_cache_baseline": options.cache_entries as f64 / options.expert_count as f64,
        "hindsight_fixed_set_coverage": fraction(oracle_hits, unique),
        "previous_callback_recall": fraction(prev_hits, prev_accesses),
        "segment_count": segments,
        "by_layer": per_layer,
        "note": "Offline, per-layer callback windows without request boundaries. Hindsight fixed-set coverage is a non-causal upper bound, not the exact SRP/SCH implementation. Previous-callback overlap is a simple training-free diagnostic, not model-output or prefetch latency proof."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn run(data: &str, experts: usize, slots: usize, window: usize) -> Result<Value> {
        analyse_reader(
            Cursor::new(data.as_bytes()),
            Options {
                expert_count: experts,
                cache_entries: slots,
                segment_lookups: window,
            },
        )
    }

    #[test]
    fn stable_expert_and_duplicates_are_counted_once_per_callback() {
        let r = run("0 2 1 1\n0 2 1 1\n0 1 1\n", 8, 1, 2).unwrap();
        assert_eq!(r["selected_ids"], 5);
        assert_eq!(r["duplicates_removed_within_callbacks"], 2);
        assert_eq!(r["distinct_within_callback_accesses"], 3);
        assert_eq!(r["hindsight_fixed_set_coverage"], 1.0);
        assert_eq!(r["previous_callback_recall"], 1.0);
        assert_eq!(r["segment_count"], 2);
    }

    #[test]
    fn alternating_experts_have_zero_previous_overlap() {
        let r = run("0 1 0\n0 1 1\n0 1 0\n0 1 1\n", 4, 1, 4).unwrap();
        assert_eq!(r["hindsight_fixed_set_coverage"], 0.5);
        assert_eq!(r["previous_callback_recall"], 0.0);
        assert_eq!(r["uniform_cache_baseline"], 0.25);
    }

    #[test]
    fn interleaved_layers_have_independent_windows() {
        let r = run("3 1 0\n5 1 1\n3 1 0\n5 1 1\n", 4, 1, 2).unwrap();
        assert_eq!(r["layer_count"], 2);
        assert_eq!(r["hindsight_fixed_set_coverage"], 1.0);
        assert_eq!(r["previous_callback_recall"], 1.0);
        assert_eq!(r["by_layer"][0]["layer"], 3);
    }

    #[test]
    fn final_partial_window_counts() {
        let r = run("0 1 0\n0 1 1\n0 1 2\n", 4, 1, 2).unwrap();
        assert_eq!(r["segment_count"], 2);
        assert_eq!(r["hindsight_fixed_set_coverage"], 2.0 / 3.0);
    }

    #[test]
    fn one_callback_has_no_prior_recall() {
        let r = run("10 3 3 3 3", 8, 2, 10).unwrap();
        assert!(r["previous_callback_recall"].is_null());
        assert_eq!(r["hindsight_fixed_set_coverage"], 1.0);
    }

    #[test]
    fn compact_ids_preserve_maximum_expert_and_reused_layer_buffers() {
        let r = run("0 4 65535 2 65535 1\n1 2 3 2\n0 3 2 65535 4\n", 65536, 2, 2).unwrap();
        assert_eq!(r["selected_ids"], 9);
        assert_eq!(r["distinct_within_callback_accesses"], 8);
        assert_eq!(r["duplicates_removed_within_callbacks"], 1);
        assert_eq!(r["previous_callback_recall"], 2.0 / 3.0);
        assert_eq!(r["hindsight_fixed_set_coverage"], 0.75);
    }

    #[test]
    fn oversized_line_is_rejected_without_reading_the_remainder() {
        let data = vec![b' '; MAX_LINE * 4];
        let mut reader = Cursor::new(data);
        assert!(analyse_reader(
            &mut reader,
            Options {
                expert_count: 8,
                cache_entries: 1,
                segment_lookups: 2,
            }
        )
        .is_err());
        assert_eq!(reader.position(), (MAX_LINE + 1) as u64);
    }

    #[test]
    fn rejects_bad_inputs_and_limits() {
        for input in [
            "",
            "0 2 1\n",
            "0 1 8\n",
            "0 0\n",
            "0 1 0 2\n",
            "oops 1 0\n",
            "0 a 1\n",
            "0 1 -1\n",
            "0 1 0\n\n",
        ] {
            assert!(run(input, 8, 1, 2).is_err(), "accepted {input:?}");
        }
        assert!(run("0 1 0\n", 8, 0, 2).is_err());
        assert!(run("0 1 0\n", 8, 9, 2).is_err());
        assert!(run("0 1 0\n", 8, 1, 0).is_err());
        assert!(run("0 1 0\n", 8, 1, 4097).is_err());
        let oversized = format!("0 1 0{}\n", " ".repeat(MAX_LINE));
        assert!(run(&oversized, 8, 1, 2).is_err());
    }
}
