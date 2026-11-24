//! Pick the experts a model actually uses, from a native routing trace, for a pruning trial.
//! No model or GPU access. Trace format per line: `layer n_ids id0 id1 ...`.
//!
//! For every layer the most used experts are kept, up to a fraction of the layer's experts. The
//! result is a keep list the engine can apply at routing time (`LLAMA_MOE_KEEP_FILE`), so the
//! effect of pruning on speed and answers can be measured before any model file is rewritten.
//! Use a trace from prompts that are NOT the ones the trial is scored on.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, Write},
    path::Path,
};

const MAX_FILE: u64 = 1024 * 1024 * 1024;
const MAX_LINE: usize = 1 << 20;

#[derive(Clone, Debug)]
pub struct Options {
    /// Routed experts per layer.
    pub expert_count: usize,
    /// Experts selected per token; a line's id count must be a multiple of it.
    pub expert_used: usize,
    /// Share of each layer's experts to keep, in (0, 1].
    pub keep_fraction: f64,
    /// Bytes of one expert across its tensors, to report sizes.
    pub expert_bytes: Option<u64>,
    /// Weigh each use by its place in the token's routing order (first choice counts `expert_used`,
    /// last choice 1) instead of counting every use once. The trace lists a token's experts strongest
    /// first, so this favours experts the router relies on over ones that only fill the last places.
    pub weigh_by_rank: bool,
}

/// Per layer (trace layer number): use count of every expert.
fn count<R: BufRead>(mut reader: R, options: &Options) -> Result<(BTreeMap<u64, Vec<u64>>, u64)> {
    let mut counts = BTreeMap::<u64, Vec<u64>>::new();
    let mut skipped = 0u64;
    let mut line = String::new();
    let mut number = 0usize;
    loop {
        line.clear();
        let size = reader.read_line(&mut line)?;
        if size == 0 {
            break;
        }
        number += 1;
        ensure!(size <= MAX_LINE, "line {number}: longer than {MAX_LINE} bytes");
        let mut words = line.split_ascii_whitespace();
        let Some(first) = words.next() else {
            continue;
        };
        let layer = first.parse::<u64>().with_context(|| format!("line {number}: invalid layer"))?;
        let n = words
            .next()
            .with_context(|| format!("line {number}: missing count"))?
            .parse::<usize>()
            .with_context(|| format!("line {number}: invalid count"))?;
        if n == 0 || n % options.expert_used != 0 {
            skipped += 1;
            continue;
        }
        let row = counts.entry(layer).or_insert_with(|| vec![0; options.expert_count]);
        let mut seen = 0usize;
        for word in words {
            let id = word.parse::<usize>().with_context(|| format!("line {number}: invalid expert id"))?;
            ensure!(id < options.expert_count, "line {number}: expert {id} is not below {}", options.expert_count);
            let rank = seen % options.expert_used;
            row[id] += if options.weigh_by_rank { (options.expert_used - rank) as u64 } else { 1 };
            seen += 1;
        }
        ensure!(seen == n, "line {number}: {seen} ids for a count of {n}");
    }
    Ok((counts, skipped))
}

/// The kept expert ids of one layer: most used first, ties to the lower id, never-used experts last.
fn keep_of(row: &[u64], keep: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].cmp(&row[a]).then(a.cmp(&b)));
    order.truncate(keep);
    order.sort_unstable();
    order
}

pub fn plan<R: BufRead>(reader: R, options: &Options) -> Result<(Value, String)> {
    ensure!(options.expert_count > 0 && options.expert_used > 0, "expert counts must be positive");
    ensure!(options.expert_used <= options.expert_count, "experts per token exceed the expert count");
    ensure!(
        options.keep_fraction > 0.0 && options.keep_fraction <= 1.0,
        "keep fraction must be above 0 and at most 1"
    );
    let (counts, skipped) = count(reader, options)?;
    ensure!(!counts.is_empty(), "no usable trace lines");
    let keep = ((options.expert_count as f64 * options.keep_fraction).ceil() as usize)
        .clamp(options.expert_used, options.expert_count);
    let mut text = String::new();
    let mut layers = Vec::new();
    let (mut uses_all, mut uses_kept, mut never_used, mut worst) = (0u64, 0u64, 0usize, 1.0f64);
    for (layer, row) in &counts {
        let kept = keep_of(row, keep);
        let total: u64 = row.iter().sum();
        let covered: u64 = kept.iter().map(|&e| row[e]).sum();
        let share = if total == 0 { 1.0 } else { covered as f64 / total as f64 };
        worst = worst.min(share);
        uses_all += total;
        uses_kept += covered;
        never_used += row.iter().filter(|&&n| n == 0).count();
        text.push_str(&layer.to_string());
        for e in &kept {
            text.push(' ');
            text.push_str(&e.to_string());
        }
        text.push('\n');
        layers.push(json!({"layer": layer, "uses": total, "share_of_uses_kept": share}));
    }
    let n_layers = counts.len() as u64;
    let report = json!({
        "schema": "twarok.expert_keep.v1",
        "layers": n_layers,
        "experts_per_layer": options.expert_count,
        "kept_per_layer": keep,
        "keep_fraction_applied": keep as f64 / options.expert_count as f64,
        "trace_uses": uses_all,
        "share_of_trace_uses_kept": if uses_all == 0 { 1.0 } else { uses_kept as f64 / uses_all as f64 },
        "lowest_layer_share_kept": worst,
        "experts_never_used_in_trace": never_used,
        "skipped_lines": skipped,
        "weighed_by_rank": options.weigh_by_rank,
        "kept_expert_bytes": options.expert_bytes.map(|b| b * keep as u64 * n_layers),
        "all_expert_bytes": options.expert_bytes.map(|b| b * options.expert_count as u64 * n_layers),
        "per_layer": layers,
        "note": "Shares are measured on the trace itself, which overstates coverage on other prompts. Score the trial on prompts that are not in the trace.",
    });
    Ok((report, text))
}

/// Keep list from a saliency file written by the engine's `llama-moe-saliency` tool: one line per expert,
/// `layer expert sum uses`, where `sum` adds up the norm of the expert's router-weighted output over the
/// calibration tokens that used it (the quantity REAP, arXiv 2510.13999, ranks by). Experts are ranked by
/// that sum; an expert absent from the file scores 0.
pub fn plan_from_saliency<R: BufRead>(reader: R, options: &Options) -> Result<(Value, String)> {
    ensure!(options.expert_count > 0 && options.expert_used > 0, "expert counts must be positive");
    ensure!(options.expert_used <= options.expert_count, "experts per token exceed the expert count");
    ensure!(
        options.keep_fraction > 0.0 && options.keep_fraction <= 1.0,
        "keep fraction must be above 0 and at most 1"
    );
    let mut scores = BTreeMap::<u64, Vec<(f64, u64)>>::new();
    for (index, line) in reader.lines().enumerate() {
        let line = line?;
        let number = index + 1;
        ensure!(line.len() <= MAX_LINE, "line {number}: too long");
        let words: Vec<&str> = line.split_ascii_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        ensure!(words.len() == 4, "line {number}: expected `layer expert sum uses`");
        let layer = words[0].parse::<u64>().with_context(|| format!("line {number}: invalid layer"))?;
        let expert = words[1].parse::<usize>().with_context(|| format!("line {number}: invalid expert"))?;
        let sum = words[2].parse::<f64>().with_context(|| format!("line {number}: invalid sum"))?;
        let uses = words[3].parse::<u64>().with_context(|| format!("line {number}: invalid use count"))?;
        ensure!(expert < options.expert_count, "line {number}: expert {expert} is not below {}", options.expert_count);
        ensure!(sum.is_finite() && sum >= 0.0, "line {number}: sum must be finite and not negative");
        scores.entry(layer).or_insert_with(|| vec![(0.0, 0); options.expert_count])[expert] = (sum, uses);
    }
    ensure!(!scores.is_empty(), "no usable saliency lines");
    let keep = ((options.expert_count as f64 * options.keep_fraction).ceil() as usize)
        .clamp(options.expert_used, options.expert_count);
    let mut text = String::new();
    let (mut all, mut kept_sum, mut uses_all, mut uses_kept, mut worst) = (0.0f64, 0.0f64, 0u64, 0u64, 1.0f64);
    for (layer, row) in &scores {
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].0.total_cmp(&row[a].0).then(a.cmp(&b)));
        order.truncate(keep);
        order.sort_unstable();
        let total: f64 = row.iter().map(|c| c.0).sum();
        let covered: f64 = order.iter().map(|&e| row[e].0).sum();
        worst = worst.min(if total > 0.0 { covered / total } else { 1.0 });
        all += total;
        kept_sum += covered;
        uses_all += row.iter().map(|c| c.1).sum::<u64>();
        uses_kept += order.iter().map(|&e| row[e].1).sum::<u64>();
        text.push_str(&layer.to_string());
        for e in &order {
            text.push(' ');
            text.push_str(&e.to_string());
        }
        text.push('\n');
    }
    let n_layers = scores.len() as u64;
    let report = json!({
        "schema": "twarok.expert_keep.v1",
        "ranked_by": "saliency",
        "layers": n_layers,
        "experts_per_layer": options.expert_count,
        "kept_per_layer": keep,
        "share_of_saliency_kept": if all > 0.0 { kept_sum / all } else { 1.0 },
        "lowest_layer_share_kept": worst,
        "calibration_uses": uses_all,
        "share_of_calibration_uses_kept": if uses_all == 0 { 1.0 } else { uses_kept as f64 / uses_all as f64 },
        "kept_expert_bytes": options.expert_bytes.map(|b| b * keep as u64 * n_layers),
        "all_expert_bytes": options.expert_bytes.map(|b| b * options.expert_count as u64 * n_layers),
        "note": "Shares are measured on the calibration prompts, which overstates coverage on other prompts. Score the trial on prompts that are not in the calibration set.",
    });
    Ok((report, text))
}

pub fn run_saliency(saliency: &Path, out: &Path, options: &Options) -> Result<Value> {
    let meta = std::fs::metadata(saliency).context("saliency file missing")?;
    ensure!(meta.is_file() && meta.len() <= MAX_FILE, "saliency file is not a file of at most 1 GiB");
    let (mut report, text) = plan_from_saliency(BufReader::new(File::open(saliency)?), options)?;
    File::create(out).context("cannot write the keep list")?.write_all(text.as_bytes())?;
    report["keep_file"] = json!(out.display().to_string());
    Ok(report)
}

pub fn run(trace: &Path, out: &Path, options: &Options) -> Result<Value> {
    let meta = std::fs::metadata(trace).context("routing trace missing")?;
    ensure!(meta.is_file() && meta.len() <= MAX_FILE, "routing trace is not a file of at most 1 GiB");
    let (mut report, text) = plan(BufReader::new(File::open(trace)?), options)?;
    let mut file = File::create(out).context("cannot write the keep list")?;
    file.write_all(text.as_bytes())?;
    report["keep_file"] = json!(out.display().to_string());
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn options(keep_fraction: f64) -> Options {
        Options { expert_count: 8, expert_used: 2, keep_fraction, expert_bytes: Some(100), weigh_by_rank: false }
    }

    #[test]
    fn rank_weighting_prefers_first_choices_over_frequent_last_choices() {
        // expert 3 is the first choice twice (weight 2 each = 4); expert 6 is the last choice three times (3)
        let trace = "0 2 3 6\n0 2 3 6\n0 2 1 6\n";
        let mut o = options(0.1); // keeps 2
        let (_, by_count) = plan(Cursor::new(trace), &o).unwrap();
        assert_eq!(by_count, "0 3 6\n"); // counts: 6 three times, 3 twice
        o.weigh_by_rank = true;
        let (report, by_rank) = plan(Cursor::new(trace), &o).unwrap();
        assert_eq!(by_rank, "0 3 6\n"); // weights: 3 -> 4, 6 -> 3, 1 -> 2: same set here, different order of merit
        assert_eq!(report["weighed_by_rank"], true);
        let trace2 = "0 2 3 6\n0 2 3 6\n0 2 1 6\n0 2 1 5\n0 2 1 5\n";
        let (_, c) = plan(Cursor::new(trace2), &options(0.1)).unwrap();
        assert_eq!(c, "0 1 6\n"); // counts: 1 and 6 three times each, 3 and 5 twice
        let (_, r) = plan(Cursor::new(trace2), &o).unwrap();
        assert_eq!(r, "0 1 3\n"); // weights: 1 -> 6, 3 -> 4, 6 -> 3, 5 -> 2
    }

    #[test]
    fn keeps_the_most_used_experts_of_each_layer() {
        // layer 3: expert 5 used 3x, 1 used 2x, 0 and 7 once; layer 4: only 2 and 6
        let trace = "3 2 5 1\n3 4 5 1 5 0\n3 2 7 1\n4 2 2 6\n";
        let (report, text) = plan(Cursor::new(trace), &options(0.5)).unwrap();
        assert_eq!(report["kept_per_layer"], 4);
        // layer 3 keeps 5, 1 and the two single-use experts 0 and 7; layer 4 keeps 2, 6 and the lowest unused ids
        assert_eq!(text, "3 0 1 5 7\n4 0 1 2 6\n");
        assert_eq!(report["trace_uses"], 10);
        assert_eq!(report["share_of_trace_uses_kept"], 1.0);
        assert_eq!(report["kept_expert_bytes"], 800);
        assert_eq!(report["all_expert_bytes"], 1600);
    }

    #[test]
    fn a_small_keep_set_reports_the_uses_it_loses_and_never_goes_below_experts_per_token() {
        let trace = "0 2 5 1\n0 2 5 0\n0 2 5 7\n0 2 1 0\n";
        let (report, text) = plan(Cursor::new(trace), &options(0.1)).unwrap();
        assert_eq!(report["kept_per_layer"], 2); // 10% of 8 would be 1, but a token needs 2
        assert_eq!(text, "0 0 5\n"); // layer 0 keeps 5 (3 uses) and 0 (2 uses, wins the tie with 1 by lower id)
        assert_eq!(report["share_of_trace_uses_kept"], 5.0 / 8.0);
    }

    #[test]
    fn saliency_ranking_keeps_the_strongest_experts_not_the_most_frequent() {
        // expert 2 is used often but contributes little; expert 7 is used once and contributes most
        let file = "0 2 1.5 30\n0 7 9.0 1\n0 4 4.0 5\n\n1 0 2.0 3\n";
        let (report, text) = plan_from_saliency(Cursor::new(file), &options(0.1)).unwrap(); // keeps 2 per layer
        assert_eq!(text, "0 4 7\n1 0 1\n"); // layer 1 has one scored expert; the lowest unscored id fills the place
        assert_eq!(report["ranked_by"], "saliency");
        assert_eq!(report["share_of_saliency_kept"], (13.0 + 2.0) / (14.5 + 2.0));
        assert_eq!(report["share_of_calibration_uses_kept"], (6.0 + 3.0) / 39.0);
        assert!(plan_from_saliency(Cursor::new("0 9 1.0 1\n"), &options(0.5)).is_err()); // expert out of range
        assert!(plan_from_saliency(Cursor::new("0 1 -1.0 1\n"), &options(0.5)).is_err());
        assert!(plan_from_saliency(Cursor::new("0 1 1.0\n"), &options(0.5)).is_err());
    }

    #[test]
    fn rejects_bad_ids_counts_and_fractions() {
        assert!(plan(Cursor::new("0 2 1 9\n"), &options(0.5)).is_err());
        assert!(plan(Cursor::new("0 2 1\n"), &options(0.5)).is_err());
        assert!(plan(Cursor::new("0 2 1 2\n"), &options(0.0)).is_err());
        assert!(plan(Cursor::new("0 3 1 2 3\n"), &options(0.5)).is_err()); // only a skipped line: nothing usable
    }
}
