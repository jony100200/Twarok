//! Sequential, owned-process A/B trials. No permanent configuration mutation.
use super::{smoke::smoke_inner, Backend, SmokeOptions};
use crate::{
    acceptance::BenchWorkload,
    expert_tuning::{Policy, MAX_PREFETCH, SHARE_SCALE},
    memory_profile::MemoryProfile,
    native_backend_probe::BackendKind,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

const BASE: Policy = Policy {
    share_q16: 0,
    prefetch: 0,
};
const ROUNDS: usize = 3;

#[derive(Clone, Debug)]
struct Sample {
    digest: String,
    placement: String,
    elapsed_us: u64,
    host_peak_mib: u64,
    observed_gpu_mib: u64,
    completed_tokens: u64,
}

impl Sample {
    fn from_receipt(r: &Value) -> Result<Self> {
        ensure!(
            r["native_process_stopped"] == true
                && r["all_output_pairs_match"] == true
                && r["long_decode"]["all_samples_qualify"] == true
                && r["native_gpu_offload"]["positive_moe_cache_allocation_reported"] == true,
            "expert sweep trial did not qualify"
        );
        let ms = r["direct"]["latency_ms_p50"]
            .as_f64()
            .context("missing latency")?;
        ensure!(
            ms.is_finite() && ms > 0.0 && ms <= 600_000.0,
            "invalid trial latency"
        );
        let host = r["peak_child_rss_kib"]
            .as_u64()
            .context("missing peak host RSS")?
            .div_ceil(1024);
        let gpu_start = r["gpu_process_memory"]["largest_adapter_dedicated_mib"]
            .as_u64()
            .context("missing ready GPU observation")?;
        let gpu_end = r["_tuning_gpu_end_mib"]
            .as_u64()
            .context("missing end GPU observation")?;
        ensure!(
            host > 0 && gpu_start > 0 && gpu_end > 0,
            "missing memory observations"
        );
        let digest = r["_tuning_output_digest"]
            .as_str()
            .context("missing output digest")?;
        let placement = r["_tuning_placement_fingerprint"]
            .as_str()
            .context("missing placement fingerprint")?;
        let tokens = r["direct"]["completion_tokens"][0]
            .as_u64()
            .context("missing token count")?;
        ensure!(
            digest.len() == 64 && placement.len() == 64 && tokens >= 128,
            "invalid trial identity or token count"
        );
        Ok(Self {
            digest: digest.into(),
            placement: placement.into(),
            elapsed_us: (ms * 1000.0).ceil() as u64,
            host_peak_mib: host,
            observed_gpu_mib: gpu_start.max(gpu_end),
            completed_tokens: tokens,
        })
    }
}

/// Stop a sweep before launching another expensive trial if exactness has failed.
fn verify_trial_identity(reference: &Sample, trial: &Sample) -> Result<()> {
    ensure!(
        trial.placement == reference.placement,
        "resolved placement changed between trials"
    );
    ensure!(
        trial.digest == reference.digest && trial.completed_tokens == reference.completed_tokens,
        "stopping sweep after output or token-count mismatch"
    );
    Ok(())
}

fn summarize(
    base: &[Sample],
    candidate: &[Sample],
    host_limit: u64,
    gpu_limit: u64,
) -> Result<Value> {
    ensure!(
        base.len() == ROUNDS && candidate.len() == ROUNDS,
        "incomplete paired trials"
    );
    let reference = &base[0];
    ensure!(
        base.iter()
            .chain(candidate)
            .all(|s| s.placement == reference.placement),
        "resolved placement changed between trials; no comparison"
    );
    let parity = base
        .iter()
        .chain(candidate)
        .all(|s| s.digest == reference.digest && s.completed_tokens == reference.completed_tokens);
    let within = base
        .iter()
        .chain(candidate)
        .all(|s| s.host_peak_mib <= host_limit && s.observed_gpu_mib <= gpu_limit);
    let median = |samples: &[Sample]| {
        let mut t: Vec<_> = samples.iter().map(|s| s.elapsed_us).collect();
        t.sort_unstable();
        t[1]
    };
    let a = median(base);
    let b = median(candidate);
    let speed = (b as u128) * 100 <= (a as u128) * 95
        && base
            .iter()
            .zip(candidate)
            .all(|(x, y)| (y.elapsed_us as u128) * 100 <= (x.elapsed_us as u128) * 102);
    let rows = |samples: &[Sample]| {
        samples.iter().map(|s|json!({
        "elapsed_us":s.elapsed_us,"completion_tokens":s.completed_tokens,
        "peak_host_rss_mib":s.host_peak_mib,"largest_observed_gpu_mib":s.observed_gpu_mib
    })).collect::<Vec<_>>()
    };
    Ok(json!({
        "schema":"twarok.expert_sweep.v1",
        "baseline":rows(base),"candidate":rows(candidate),
        "baseline_median_us":a,"candidate_median_us":b,
        "exact_output_match_across_trials":parity,
        "observed_memory_within_limits":within,
        "timing_gate_passed":speed,
        "provisional_candidate":parity && within && speed,
        "persistent_profile_qualified":false,
        "note":"GPU memory is observed at readiness and after inference, not a peak. No profile is saved or applied. Fixed placement, one built-in workload, three paired trials; not a general quality or throughput claim."
    }))
}

pub async fn expert_sweep(
    backend: Backend,
    options: SmokeOptions,
    candidate: Policy,
    host_limit_mib: u64,
    device_limit_mib: u64,
) -> Result<Value> {
    ensure!(
        cfg!(windows),
        "expert sweep requires Windows owned GPU memory observations"
    );
    ensure!(
        matches!(backend.kind, BackendKind::Sycl | BackendKind::Vulkan)
            && backend.device.is_some()
            && backend.gpu_layers > 0,
        "expert sweep requires an explicitly selected SYCL or Vulkan GPU"
    );
    ensure!(
        candidate != BASE
            && candidate.share_q16 <= SHARE_SCALE
            && candidate.prefetch <= MAX_PREFETCH,
        "invalid candidate policy"
    );
    ensure!(candidate.prefetch == 0, "current Windows native backend lacks the explicit RAM arena required by SSD lookahead; sweep CPU share only");
    ensure!(
        host_limit_mib > 0 && device_limit_mib > 0,
        "explicit positive memory limits required"
    );
    ensure!(
        options.runs == 1
            && options.streaming
            && options.require_gpu_evidence
            && options.memory_profile == MemoryProfile::GpuMoeHot
            && options.workload == BenchWorkload::LongDecode,
        "invalid owned sweep workload"
    );
    let mut base = Vec::with_capacity(ROUNDS);
    let mut trial = Vec::with_capacity(ROUNDS);
    // Alternating order reduces systematic cache/thermal bias. One owned
    // server at a time; every trial has the existing startup/pressure gates.
    for round in 0..ROUNDS {
        for policy in if round % 2 == 0 {
            [BASE, candidate]
        } else {
            [candidate, BASE]
        } {
            let r = smoke_inner(backend.clone(), options.clone(), Some(policy)).await?;
            let s = Sample::from_receipt(&r)?;
            ensure!(
                s.host_peak_mib <= host_limit_mib && s.observed_gpu_mib <= device_limit_mib,
                "stopping sweep after a memory-limit violation"
            );
            if let Some(first) = base.first().or(trial.first()) {
                let first: &Sample = first;
                verify_trial_identity(first, &s)?;
            }
            if policy == BASE {
                base.push(s)
            } else {
                trial.push(s)
            }
        }
    }
    let mut report = summarize(&base, &trial, host_limit_mib, device_limit_mib)?;
    report["candidate_policy"] =
        json!({"share_q16":candidate.share_q16,"prefetch":candidate.prefetch});
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(us: u64) -> Sample {
        Sample {
            digest: "a".repeat(64),
            placement: "b".repeat(64),
            elapsed_us: us,
            host_peak_mib: 200,
            observed_gpu_mib: 300,
            completed_tokens: 150,
        }
    }
    #[test]
    fn exact_paired_gain_is_provisional_not_persisted() {
        let a = vec![sample(1000); 3];
        let b = vec![sample(850); 3];
        let r = summarize(&a, &b, 300, 400).unwrap();
        assert_eq!(r["provisional_candidate"], true);
        assert_eq!(r["persistent_profile_qualified"], false);
        assert!(!r.to_string().contains(&"a".repeat(64)));
    }
    #[test]
    fn changed_placement_output_memory_or_tail_rejects() {
        let a = vec![sample(1000); 3];
        let mut b = vec![sample(850); 3];
        b[1].placement = "different".into();
        assert!(summarize(&a, &b, 300, 400).is_err());
        b[1] = sample(850);
        b[1].digest = "different".into();
        assert_eq!(
            summarize(&a, &b, 300, 400).unwrap()["provisional_candidate"],
            false
        );
        b[1] = sample(850);
        b[1].observed_gpu_mib = 401;
        assert_eq!(
            summarize(&a, &b, 300, 400).unwrap()["provisional_candidate"],
            false
        );
        b[1] = sample(1030);
        assert_eq!(
            summarize(&a, &b, 300, 400).unwrap()["provisional_candidate"],
            false
        );
    }
    #[test]
    fn incompatible_trial_stops_before_another_launch() {
        let reference = sample(1000);
        let mut candidate = sample(850);
        assert!(verify_trial_identity(&reference, &candidate).is_ok());
        candidate.completed_tokens += 1;
        assert!(verify_trial_identity(&reference, &candidate).is_err());
        candidate = sample(850);
        candidate.digest = "different".into();
        assert!(verify_trial_identity(&reference, &candidate).is_err());
        candidate = sample(850);
        candidate.placement = "different".into();
        assert!(verify_trial_identity(&reference, &candidate).is_err());
    }
    #[test]
    fn missing_receipt_or_gpu_peak_cannot_be_invented() {
        assert!(Sample::from_receipt(&json!({})).is_err());
        let r = json!({"native_process_stopped":true,"all_output_pairs_match":true,
            "long_decode":{"all_samples_qualify":true},"native_gpu_offload":{"positive_moe_cache_allocation_reported":true},
            "direct":{"latency_ms_p50":20.0,"completion_tokens":[150]},"peak_child_rss_kib":1000,
            "gpu_process_memory":{"largest_adapter_dedicated_mib":256}});
        assert!(Sample::from_receipt(&r).is_err());
    }
}
