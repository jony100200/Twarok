//! `twarok doctor`: what this machine can run, answered before anything loads.
//!
//! Four read-only sections, each with its own verdict: the engine (found,
//! probed, backends and devices), the GPUs (engine free-VRAM figure next to
//! the OS accounting of VRAM in use, so a stale engine figure is visible),
//! the host (physical RAM, commit headroom), and optionally one model (the
//! placement `twarok run` would choose and whether host RAM covers it). An
//! upstream check runs only when a URL is given. Nothing here allocates GPU
//! memory or reads model weights beyond the GGUF headers.
use crate::{
    gguf, memory,
    memory_profile::MemoryProfile,
    native_backend_probe::{self, BackendKind},
    run,
};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const MIB: u64 = 1024 * 1024;
/// Host RAM the planner keeps beyond the host-resident experts (matches the
/// `gpu-moe-hot` preflight).
// Same floor as memory_profile (owner decision 2026-11-04), same override.
fn host_ram_floor_mib() -> u64 {
    crate::memory_profile::ram_floor_mib()
}
/// Smallest difference between the OS's VRAM-in-use figure and what the engine
/// accounts for that is reported as a stale engine figure.
const STALE_VRAM_SLACK_MIB: u64 = 2048;

#[derive(Debug, Clone, Default)]
pub struct DoctorOptions {
    pub server: Option<PathBuf>,
    pub model: Option<PathBuf>,
    pub context: u32,
    pub upstream: Option<String>,
    /// Plan for this device instead of the automatic choice (same as `run --device`).
    pub device: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verdict {
    Ok,
    Warn,
    Fail,
}

impl Verdict {
    fn label(self) -> &'static str {
        match self {
            Verdict::Ok => "OK  ",
            Verdict::Warn => "WARN",
            Verdict::Fail => "FAIL",
        }
    }
    fn name(self) -> &'static str {
        match self {
            Verdict::Ok => "ok",
            Verdict::Warn => "warn",
            Verdict::Fail => "fail",
        }
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub lines: Vec<String>,
    pub sections: serde_json::Map<String, Value>,
    pub worst: Option<Verdict>,
}

impl Report {
    fn say(&mut self, verdict: Verdict, section: &str, text: impl Into<String>) {
        let text = text.into();
        self.lines
            .push(format!("[{}] {section}: {text}", verdict.label()));
        self.worst = Some(self.worst.map_or(verdict, |worst| worst.max(verdict)));
    }
    fn note(&mut self, text: impl Into<String>) {
        self.lines.push(format!("       {}", text.into()));
    }
    pub fn to_json(&self) -> Value {
        json!({
            "schema": "twarok.doctor.v1",
            "verdict": self.worst.map_or("ok", Verdict::name),
            "sections": Value::Object(self.sections.clone()),
            "note": "Read-only machine check. Nothing was loaded; GPU free-memory figures come from the engine's device listing and the OS adapter counters, which are different measurements."
        })
    }
    pub fn text(&self) -> String {
        let mut out = self.lines.join("\n");
        out.push('\n');
        out
    }
}

/// How much the OS says is in use on the busiest adapter beyond what the
/// engine's own listing accounts for on its busiest device. `None` when the
/// two agree within the slack; otherwise the unexplained MiB.
pub fn stale_vram_mib(devices: &[(u64, u64)], os_used_mib: &[u64]) -> Option<u64> {
    if devices.is_empty() {
        return None;
    }
    let engine_used = devices
        .iter()
        .map(|(total, free)| total.saturating_sub(*free))
        .max()
        .unwrap_or(0);
    let os_used = os_used_mib.iter().copied().max().unwrap_or(0);
    let gap = os_used.saturating_sub(engine_used);
    (gap >= STALE_VRAM_SLACK_MIB).then_some(gap)
}

/// Host RAM a hot-expert plan needs: the reserve plus the experts that stay
/// on the host.
pub fn host_ram_needed_mib(cpu_expert_layers: u64, expert_layer_mib: u64) -> u64 {
    host_ram_floor_mib().saturating_add(cpu_expert_layers.saturating_mul(expert_layer_mib))
}

pub async fn run(options: DoctorOptions) -> Result<Report> {
    let mut report = Report::default();

    // 1. Engine.
    let probe_json = match run::locate_server(options.server.clone()) {
        Err(error) => {
            report.say(Verdict::Fail, "engine", format!("{error:#}"));
            report.note(
                "fix: put llama-server next to twarok, set TWAROK_SERVER, or pass --server PATH",
            );
            report.sections.insert(
                "engine".into(),
                json!({"found": false, "error": format!("{error:#}")}),
            );
            None
        }
        Ok(server) => match native_backend_probe::probe_server_binary(&server).await {
            Err(error) => {
                report.say(
                    Verdict::Fail,
                    "engine",
                    format!("{} does not answer the probe: {error:#}", server.display()),
                );
                report.note("fix: the engine must run `--version`, `--help` and `--list-devices`; a missing runtime DLL (Vulkan loader, SYCL, CUDA) is the usual cause");
                report.sections.insert(
                    "engine".into(),
                    json!({"found": true, "path": server.display().to_string(), "probed": false, "error": format!("{error:#}")}),
                );
                None
            }
            Ok(probe) => {
                let value = probe.to_json();
                let caps = &value["capabilities"];
                let flags: Vec<&str> = [
                    "n_cpu_moe",
                    "moe_cache_mib",
                    "native_fit",
                    "load_mode",
                    "spec_type",
                    "flash_attn",
                ]
                .into_iter()
                .filter(|name| caps[*name] == true)
                .collect();
                report.say(
                    Verdict::Ok,
                    "engine",
                    format!(
                        "{} ({}, backend {})",
                        server.display(),
                        value["version"].as_str().unwrap_or("unknown version"),
                        value["backend"].as_str().unwrap_or("unknown")
                    ),
                );
                report.note(format!(
                    "features: {}",
                    if flags.is_empty() {
                        "none of the planner flags".to_string()
                    } else {
                        flags.join(", ")
                    }
                ));
                let mut section =
                    json!({"found": true, "path": server.display().to_string(), "probed": true});
                section["probe"] = value.clone();
                report.sections.insert("engine".into(), section);
                Some(value)
            }
        },
    };

    // 2. GPUs: engine listing corrected by the OS accounting of each card, so
    // the plan below is computed from the same figure `twarok run` uses.
    let os_adapters = run::os_adapters();
    let mut probe_json = probe_json;
    if let (Some(value), Ok(adapters)) = (probe_json.as_mut(), &os_adapters) {
        run::reconcile_free_with_os(value, adapters);
    }
    let devices: Vec<Value> = probe_json
        .as_ref()
        .and_then(|v| v["devices"].as_array())
        .cloned()
        .unwrap_or_default();
    let mapped = devices.iter().any(|d| d.get("os_total_mb").is_some());
    let os_used: Result<Vec<u64>> = os_adapters
        .as_ref()
        .map(|list| list.iter().map(|a| a.used_mib).collect())
        .map_err(|e| anyhow::anyhow!("{e:#}"));
    if devices.is_empty() {
        if probe_json.is_some() {
            let note = if let Ok(ref adapters) = os_adapters {
                if !adapters.is_empty() {
                    let names: Vec<&str> = adapters.iter().map(|a| a.name.as_str()).collect();
                    format!(
                        "the engine enumerated no GPU (host has OS device {}; engine is CPU-only or lacks GPU runtime); models will run on the CPU",
                        names.join(", ")
                    )
                } else {
                    "the engine enumerated no GPU; models will run on the CPU".to_string()
                }
            } else {
                "the engine enumerated no GPU; models will run on the CPU".to_string()
            };
            report.say(Verdict::Warn, "gpu", note);
        }
    } else {
        for d in &devices {
            let (id, name) = (
                d["id"].as_str().unwrap_or("?"),
                d["name"].as_str().unwrap_or(""),
            );
            let (total, free) = (
                d["total_mb"].as_u64().unwrap_or(0),
                d["free_mb"].as_u64().unwrap_or(0),
            );
            if run::is_integrated_gpu(name) {
                report.say(
                    Verdict::Ok,
                    "gpu",
                    format!("{id} {name}: integrated GPU, {free} MiB of shared system RAM reported free; chosen only when no discrete GPU exists"),
                );
            } else if let Some(engine_free) = d["engine_free_mb"].as_u64() {
                // A gap of a few hundred MiB is the desktop and driver reservations
                // on a display card; from the stale-figure slack up it is another
                // process holding the card, which the engine's figure hides.
                let (os_used, os_total) = (
                    d["os_used_mb"].as_u64().unwrap_or(0),
                    d["os_total_mb"].as_u64().unwrap_or(0),
                );
                if engine_free.saturating_sub(free) >= STALE_VRAM_SLACK_MIB {
                    report.say(
                        Verdict::Warn,
                        "gpu",
                        format!("{id} {name}: {free} MiB usable; the engine reports {engine_free} MiB free but the OS accounts {os_used} MiB in use of {os_total} MiB on this card (another process holds it); the plan uses {free} MiB"),
                    );
                } else {
                    report.say(
                        Verdict::Ok,
                        "gpu",
                        format!("{id} {name}: {free} MiB usable (engine figure {engine_free} MiB; the OS accounts {os_used} MiB in use of {os_total} MiB on this card)"),
                    );
                }
            } else if let Some(os_used) = d["os_used_mb"].as_u64() {
                report.say(
                    Verdict::Ok,
                    "gpu",
                    format!(
                        "{id} {name}: {free} MiB free of {total} MiB (engine figure; the OS accounts {os_used} MiB in use of {} MiB on this card)",
                        d["os_total_mb"].as_u64().unwrap_or(0)
                    ),
                );
            } else {
                report.say(
                    Verdict::Ok,
                    "gpu",
                    format!("{id} {name}: {free} MiB free of {total} MiB (engine figure; no OS adapter of this name to cross-check)"),
                );
            }
        }
    }
    let pairs: Vec<(u64, u64)> = devices
        .iter()
        .map(|d| {
            (
                d["total_mb"].as_u64().unwrap_or(0),
                d["engine_free_mb"]
                    .as_u64()
                    .or(d["free_mb"].as_u64())
                    .unwrap_or(0),
            )
        })
        .collect();
    match (&os_adapters, &os_used) {
        (Ok(adapters), Ok(list)) if !adapters.is_empty() => {
            let has_accounting = adapters.iter().any(|a| a.total_mib > 0);
            if has_accounting {
                let shown: Vec<String> = adapters
                    .iter()
                    .map(|a| format!("{} MiB of {} MiB on {}", a.used_mib, a.total_mib, a.name))
                    .collect();
                report.note(format!("OS dedicated VRAM in use: {}", shown.join("; ")));
                // Names that match no OS adapter fall back to the aggregate check.
                if !mapped {
                    if let Some(gap) = stale_vram_mib(&pairs, list) {
                        report.say(
                            Verdict::Warn,
                            "gpu",
                            format!("the engine's free-VRAM figure does not reflect at least {gap} MiB another process holds; a plan computed from it can be too optimistic and the native allocation is the final check"),
                        );
                    }
                }
            } else {
                let names: Vec<&str> = adapters.iter().map(|a| a.name.as_str()).collect();
                report.note(format!(
                    "OS devices: {} (dedicated VRAM counters unavailable on Linux)",
                    names.join(", ")
                ));
            }
        }
        (Ok(_), _) => {}
        (Err(error), _) => report.note(format!("OS VRAM counters unavailable: {error:#}")),
    }
    report.sections.insert(
        "gpu".into(),
        json!({
            "engine_devices": devices,
            "os_adapters": os_adapters.as_ref().ok().map(|list| list.iter().map(|a| json!({"name": a.name, "total_mb": a.total_mib, "used_mb": a.used_mib})).collect::<Vec<_>>()),
            "os_dedicated_used_mib": os_used.as_ref().ok().cloned(),
            "stale_engine_free_mib": os_used.as_ref().ok().and_then(|list| if mapped { None } else { stale_vram_mib(&pairs, list) }),
        }),
    );

    // 3. Host RAM.
    let host = tokio::task::spawn_blocking(|| memory::observe(200))
        .await
        .context("host memory observation task failed")?;
    let mut host_available_mib = None;
    match host {
        Ok(value) => {
            let total = value["physical_total_mib"].as_u64().unwrap_or(0);
            let available = value["physical_available_mib"].as_u64().unwrap_or(0);
            host_available_mib = Some(available);
            let verdict = if available < host_ram_floor_mib() {
                Verdict::Warn
            } else {
                Verdict::Ok
            };
            report.say(
                verdict,
                "host",
                format!("{available} MiB RAM available of {total} MiB"),
            );
            if let Some(headroom) = value["commit_headroom_mib"].as_u64() {
                report.note(format!("commit headroom {headroom} MiB"));
            }
            report.sections.insert("host".into(), value);
        }
        Err(error) => {
            report.say(
                Verdict::Warn,
                "host",
                format!("RAM observation unavailable: {error:#}"),
            );
            report
                .sections
                .insert("host".into(), json!({"error": format!("{error:#}")}));
        }
    }

    // 4. Model: the plan `twarok run` would choose.
    if let Some(model) = &options.model {
        model_section(
            &mut report,
            probe_json.as_ref(),
            model,
            options.context,
            host_available_mib,
            options.device.as_deref(),
        );
    }

    // 5. Upstream, only when asked.
    if let Some(upstream) = &options.upstream {
        upstream_section(&mut report, upstream).await;
    }

    Ok(report)
}

fn model_section(
    report: &mut Report,
    probe_json: Option<&Value>,
    model: &Path,
    context: u32,
    host_available_mib: Option<u64>,
    device: Option<&str>,
) {
    let inspected = match gguf::inspect(model) {
        Ok(value) => value,
        Err(error) => {
            report.say(
                Verdict::Fail,
                "model",
                format!("{}: {error:#}", model.display()),
            );
            report.sections.insert(
                "model".into(),
                json!({"path": model.display().to_string(), "error": format!("{error:#}")}),
            );
            return;
        }
    };
    let model_bytes = gguf::model_total_bytes(model).unwrap_or(0);
    let model_mib = model_bytes.div_ceil(MIB);
    let tensors = &inspected["tensors"];
    let arch = inspected["metadata"]["general.architecture"]
        .as_str()
        .unwrap_or("unknown architecture");
    report.say(
        Verdict::Ok,
        "model",
        format!("{} ({arch}, {model_mib} MiB on disk)", model.display()),
    );
    let fs_info = crate::hardware_calibration::detect_mount_fs(model);
    if let Some(fs) = &fs_info {
        if fs.is_fuse_ntfs {
            report.say(
                Verdict::Warn,
                "filesystem",
                format!(
                    "{} is mounted via '{}' (FUSE NTFS-3g; random SSD reads run slower than kernel ext4/xfs/ntfs3)",
                    fs.mount_point, fs.fs_type
                ),
            );
        }
    }
    let mut section = json!({
        "path": model.display().to_string(),
        "architecture": arch,
        "file_mib": model_mib,
        "filesystem": fs_info.as_ref().map(|f| json!({
            "mount": f.mount_point,
            "type": f.fs_type,
            "fuse_ntfs_penalty": f.is_fuse_ntfs,
        })),
        "tensors": tensors.clone(),
        "context": context,
    });

    let Some(probe_json) = probe_json else {
        report.say(
            Verdict::Warn,
            "plan",
            "no engine to plan against (see the engine line)",
        );
        report.sections.insert("model".into(), section);
        return;
    };
    match run::decide(
        probe_json,
        &inspected,
        model_bytes,
        BackendKind::Auto,
        device,
    ) {
        Err(error) => {
            report.say(Verdict::Fail, "plan", format!("{error:#}"));
            section["plan_error"] = json!(format!("{error:#}"));
        }
        Ok(plan) => {
            for reason in &plan.reasons {
                report.note(reason.clone());
            }
            if let Some(gap) = report.sections["gpu"]["stale_engine_free_mib"].as_u64() {
                report.note(format!(
                    "planned against the engine's free-VRAM figure, which misses at least {gap} MiB held by another process (see the gpu warning)"
                ));
            }
            section["plan"] = json!({
                "backend": format!("{:?}", plan.backend),
                "device": plan.device,
                "gpu_layers": plan.gpu_layers,
                "profile": plan.profile.name(),
                "reasons": plan.reasons,
            });
            if plan.profile == MemoryProfile::GpuMoeHot {
                hot_plan_lines(
                    report,
                    &mut section,
                    probe_json,
                    &inspected,
                    &plan,
                    context,
                    host_available_mib,
                );
            } else {
                report.say(
                    Verdict::Ok,
                    "plan",
                    format!(
                        "{} on {}",
                        plan.profile.name(),
                        plan.device.as_deref().unwrap_or("CPU")
                    ),
                );
            }
        }
    }
    report.sections.insert("model".into(), section);
}

fn hot_plan_lines(
    report: &mut Report,
    section: &mut Value,
    probe_json: &Value,
    inspected: &Value,
    plan: &run::RunPlan,
    context: u32,
    host_available_mib: Option<u64>,
) {
    let tensors = &inspected["tensors"];
    if let Some(ple) = MemoryProfile::qwen4_ple_budget(inspected, &probe_json["capabilities"]) {
        report.say(
            Verdict::Ok,
            "ple_budget",
            format!("{} MiB PLE table may be file-backed; {} MiB main weights (placement not yet verified)",
                ple["layer_embedding_bytes"].as_u64().unwrap_or(0).div_ceil(MIB),
                ple["main_weight_bytes"].as_u64().unwrap_or(0).div_ceil(MIB)),
        );
        section["ple_budget"] = ple;
    }
    if tensors["sizes_complete"] != true {
        report.say(
            Verdict::Fail,
            "plan",
            "gpu-moe-hot needs complete tensor sizes and this file has an unknown tensor type",
        );
        return;
    }
    let expert_mib = tensors["expert_bytes"].as_u64().unwrap_or(0).div_ceil(MIB);
    let layers = tensors["expert_layers"].as_u64().unwrap_or(0);
    let (kv_mib, kv_source) =
        MemoryProfile::kv_estimate_mib(&inspected["metadata"], u64::from(context));
    let free = probe_json["devices"]
        .as_array()
        .and_then(|list| {
            list.iter()
                .find(|d| d["id"].as_str() == plan.device.as_deref())
                .and_then(|d| d["free_mb"].as_u64())
        })
        .unwrap_or(0);
    if let Some(candidate) = MemoryProfile::qwen4_ple_hot_candidate(
        inspected,
        &probe_json["capabilities"],
        kv_mib,
        free,
        plan.device.as_deref(),
    ) {
        report.say(Verdict::Warn, "ple_candidate", format!(
            "conditional PLE-backed plan: {} MiB GPU total, {} MiB expert cache; runtime qualification required",
            candidate["gpu_total_mib"], candidate["gpu_expert_cache_mib"]
        ));
        section["ple_hot_candidate"] = candidate;
    }
    match MemoryProfile::plan_hot_for_device(tensors, kv_mib, free, plan.device.as_deref()) {
        None => {
            report.say(
                Verdict::Fail,
                "plan",
                format!("even with all {layers} expert layers in host RAM the dense weights, KV estimate ({kv_mib} MiB at {context} ctx) and reserve exceed {free} MiB free; use a smaller quant or ssd-vram-moe-cache"),
            );
            section["hot_plan"] = json!({"fits": false});
        }
        Some(hot) => {
            let needed = host_ram_floor_mib().saturating_add(hot.host_expert_mib);
            let mut host_ok = host_available_mib.is_none_or(|available| available >= needed);
            let tier2_ram_mib = if !host_ok && probe_json["capabilities"]["moe_ram_mib"] == true {
                host_available_mib
                    .and_then(|avail| MemoryProfile::bounded_moe_ram_mib(avail, expert_mib))
            } else {
                None
            };
            if tier2_ram_mib.is_some() {
                host_ok = true;
            }
            let placement = if hot.cpu_expert_layers == 0 {
                "all weights resident on the GPU".to_string()
            } else {
                format!(
                    "experts from first {} transformer layers in host RAM ({} MiB), {} MiB GPU expert cache, {} MiB weights on the GPU",
                    hot.cpu_expert_layers, hot.host_expert_mib, hot.cache_mib, hot.gpu_weight_mib
                )
            };
            let ram_desc = match tier2_ram_mib {
                Some(ram_mib) => format!(
                    "host experts {needed} MiB exceed RAM: {}",
                    crate::memory_profile::OversizeStore::current().describe(ram_mib)
                ),
                None => format!("host RAM needed {needed} MiB"),
            };
            report.say(
                if host_ok { Verdict::Ok } else { Verdict::Fail },
                "plan",
                format!(
                    "gpu-moe-hot: {placement}; KV estimate {kv_mib} MiB ({kv_source}); {ram_desc}"
                ),
            );
            if !host_ok {
                report.note("fix: free host RAM, lower --context-size, or choose a smaller quant");
            }
            section["hot_plan"] = json!({
                "fits": true,
                "cpu_expert_layers": hot.cpu_expert_layers,
                "cache_mib": hot.cache_mib,
                "gpu_weight_mib": hot.gpu_weight_mib,
                "expert_layer_mib": hot.expert_layer_mib,
                "kv_estimate_mib": hot.kv_estimate_mib,
                "kv_source": kv_source,
                "reserve_mib": hot.reserve_mib,
                "host_ram_needed_mib": needed,
                "host_ram_sufficient": host_ok,
                "tier2_moe_ram_mib": tier2_ram_mib,
            });
        }
    }
}

async fn upstream_section(report: &mut Report, upstream: &str) {
    let result = async {
        let config = crate::config::Config::new("127.0.0.1:8098".parse()?, upstream)?;
        let mut target = config.upstream;
        target.set_path("/v1/models");
        let response = crate::proxy::client()?.get(target).send().await?;
        anyhow::ensure!(
            response.status().is_success(),
            "upstream models endpoint returned {}",
            response.status()
        );
        let models: Value = response.json().await?;
        Ok::<usize, anyhow::Error>(models["data"].as_array().map_or(0, Vec::len))
    }
    .await;
    match result {
        Ok(count) => {
            report.say(
                Verdict::Ok,
                "upstream",
                format!(
                    "{upstream} responded; models advertised: {count} (generation not verified)"
                ),
            );
            report
                .sections
                .insert("upstream".into(), json!({"url": upstream, "models": count}));
        }
        Err(error) => {
            report.say(Verdict::Fail, "upstream", format!("{upstream}: {error:#}"));
            report.sections.insert(
                "upstream".into(),
                json!({"url": upstream, "error": format!("{error:#}")}),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_engine_free_figure_is_the_unexplained_gap() {
        // Engine: 23,894 total, 23,613 free (281 used); OS: 20,315 in use on one adapter.
        assert_eq!(
            stale_vram_mib(&[(23_894, 23_613)], &[20_315, 512]),
            Some(20_034)
        );
        // Engine already accounts for the usage: no warning.
        assert_eq!(stale_vram_mib(&[(23_894, 3_500)], &[20_315]), None);
        // Small gaps are driver reservations, not another process.
        assert_eq!(stale_vram_mib(&[(16_000, 15_000)], &[2_500]), None);
        // No engine listing means nothing to compare against.
        assert_eq!(stale_vram_mib(&[], &[20_000]), None);
    }

    #[test]
    fn host_ram_need_is_reserve_plus_resident_experts() {
        assert_eq!(host_ram_needed_mib(0, 466), 2048);
        assert_eq!(host_ram_needed_mib(8, 466), 2048 + 8 * 466);
    }

    #[test]
    fn verdict_only_gets_worse() {
        let mut report = Report::default();
        report.say(Verdict::Ok, "a", "x");
        assert_eq!(report.worst, Some(Verdict::Ok));
        report.say(Verdict::Warn, "b", "y");
        assert_eq!(report.worst, Some(Verdict::Warn));
        report.say(Verdict::Ok, "c", "z");
        assert_eq!(report.worst, Some(Verdict::Warn));
        report.say(Verdict::Fail, "d", "w");
        report.say(Verdict::Ok, "e", "v");
        assert_eq!(report.worst, Some(Verdict::Fail));
        assert_eq!(report.to_json()["verdict"], "fail");
        assert!(report.text().starts_with("[OK  ] a: x\n[WARN] b: y\n"));
    }
}
