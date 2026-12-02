//! `twarok run`: one model path in, a served model out, with the placement
//! decided from measured rules and printed before anything loads.
//!
//! The decisions here are the ones the benchmark rows support (Drive doc 18,
//! 2026-11-04): a sparse MoE goes to Vulkan when a Vulkan device exists (the
//! SYCL MoE path was slower and nondeterministic), gets the `gpu-moe-hot`
//! plan with an explicit layer count, and runs at 8k context; a dense model
//! that fits with 2 GiB to spare is fully resident, otherwise the native
//! `--fit` tiered profile places it. Nothing here allocates GPU memory.
use crate::{memory_profile::MemoryProfile, native_backend_probe::BackendKind};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const MIB: u64 = 1024 * 1024;
/// VRAM kept free beyond the weights for a fully resident dense model.
const DENSE_RESIDENT_RESERVE_MIB: u64 = 2048;
/// Engine and OS free figures within this distance are the same figure
/// (driver reservations differ by a few hundred MiB); beyond it the engine's
/// number is taken as stale.
const OS_FREE_SLACK_MIB: u64 = 256;

/// One physical adapter as the operating system accounts it: its name, the
/// dedicated VRAM it has, and the dedicated VRAM in use across every process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsAdapter {
    pub name: String,
    pub total_mib: u64,
    pub used_mib: u64,
}

/// The OS view of the adapters, where the platform offers one (Windows: the
/// DirectX adapter registry joined to the WDDM adapter memory counter).
#[cfg(windows)]
pub fn os_adapters() -> Result<Vec<OsAdapter>> {
    crate::windows_gpu::adapters()
}

#[cfg(not(windows))]
pub fn os_adapters() -> Result<Vec<OsAdapter>> {
    let mut adapters = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("card") && !name.contains('-') {
                let uevent = entry.path().join("device/uevent");
                let driver = std::fs::read_to_string(uevent)
                    .ok()
                    .and_then(|s| {
                        s.lines()
                            .find(|l| l.starts_with("DRIVER="))
                            .map(|l| l.trim_start_matches("DRIVER=").to_string())
                    })
                    .unwrap_or_else(|| "drm".to_string());
                adapters.push(OsAdapter {
                    name: format!("{driver} ({name})"),
                    total_mib: 0,
                    used_mib: 0,
                });
            }
        }
    }
    if adapters.is_empty() {
        if let Ok(output) = std::process::Command::new("vulkaninfo")
            .arg("--summary")
            .output()
        {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                for line in text.lines() {
                    let trimmed = line.trim();
                    if trimmed.starts_with("deviceName") {
                        if let Some((_, dev_name)) = trimmed.split_once('=') {
                            adapters.push(OsAdapter {
                                name: dev_name.trim().to_string(),
                                total_mib: 0,
                                used_mib: 0,
                            });
                        }
                    }
                }
            }
        }
    }
    if adapters.is_empty() {
        bail!("unavailable on Linux")
    } else {
        Ok(adapters)
    }
}

/// Engine device names and OS adapter descriptions differ in trademark marks
/// and spacing only ("Intel(R) Arc(TM) Pro B60 Graphics" on both sides here).
fn adapter_key(name: &str) -> String {
    name.to_ascii_lowercase()
        .replace("(r)", "")
        .replace("(tm)", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Correct each discrete device's free figure with the OS accounting of the
/// same card. The engine's `--list-devices` free VRAM comes from the driver
/// and, on the Intel Vulkan driver measured 2026-11-04, ignores memory other
/// processes hold (23,613 MiB "free" while another server held 20.9 GB). Where
/// exactly one OS adapter carries the device's name, the planning figure
/// becomes the smaller of the two; the engine's number stays as
/// `engine_free_mb` and the OS pair as `os_used_mb`/`os_total_mb`. Integrated
/// GPUs are left alone: their usable memory is shared system RAM, which the
/// dedicated counter does not cover. Returns one line per corrected device.
pub fn reconcile_free_with_os(report: &mut Value, adapters: &[OsAdapter]) -> Vec<String> {
    let mut notes = Vec::new();
    let Some(devices) = report["devices"].as_array_mut() else {
        return notes;
    };
    for device in devices {
        let name = device["name"].as_str().unwrap_or("").to_string();
        if name.is_empty() || is_integrated_gpu(&name) {
            continue;
        }
        let key = adapter_key(&name);
        let matches: Vec<&OsAdapter> = adapters
            .iter()
            .filter(|adapter| adapter_key(&adapter.name) == key)
            .collect();
        let [adapter] = matches.as_slice() else {
            continue;
        };
        let os_free = adapter.total_mib.saturating_sub(adapter.used_mib);
        let engine_free = device["free_mb"].as_u64().unwrap_or(0);
        let id = device["id"].as_str().unwrap_or("?").to_string();
        device["os_used_mb"] = json!(adapter.used_mib);
        device["os_total_mb"] = json!(adapter.total_mib);
        if engine_free > os_free.saturating_add(OS_FREE_SLACK_MIB) {
            device["engine_free_mb"] = json!(engine_free);
            device["free_mb"] = json!(os_free);
            notes.push(format!(
                "device {id} ({name}): the engine reports {engine_free} MiB free but the OS accounts {} MiB in use of {}; planning with {os_free} MiB",
                adapter.used_mib, adapter.total_mib
            ));
        }
    }
    notes
}
pub const DEFAULT_CONTEXT: u32 = 8192;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunPlan {
    pub backend: BackendKind,
    pub device: Option<String>,
    pub gpu_layers: u32,
    pub profile: MemoryProfile,
    /// One line per decision, in the order they were taken.
    pub reasons: Vec<String>,
    /// Working-set cap chosen for the engine when host RAM cannot hold the hot
    /// plan but the OS can cap (see `fallback_if_hot_plan_cannot_fit`).
    pub host_ram_cap_mib: Option<u64>,
}

/// The engine binary: an explicit path, then `TWAROK_SERVER`, then
/// `llama-server[.exe]` beside the running `twarok` executable (the bundle layout).
pub fn locate_server(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        return Ok(path);
    }
    if let Some(env) = std::env::var_os("TWAROK_SERVER") {
        let path = PathBuf::from(env);
        if path.is_file() {
            return Ok(path);
        }
        bail!("TWAROK_SERVER does not point at a file");
    }
    let exe = std::env::current_exe().context("cannot locate the twarok executable")?;
    let dir = exe.parent().context("twarok executable has no directory")?;
    for name in ["llama-server.exe", "llama-server"] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    bail!(
        "no engine found: pass --server PATH, set TWAROK_SERVER, or place llama-server beside twarok in {}",
        dir.display()
    )
}

fn device_kind(id: &str) -> Option<BackendKind> {
    let lower = id.to_ascii_lowercase();
    if lower.starts_with("vulkan") {
        Some(BackendKind::Vulkan)
    } else if lower.starts_with("sycl") {
        Some(BackendKind::Sycl)
    } else if lower.starts_with("cuda") {
        Some(BackendKind::Cuda)
    } else {
        None
    }
}

fn is_sparse_moe(model: &Value) -> bool {
    model["metadata"]
        .as_object()
        .and_then(|meta| {
            meta.iter()
                .find(|(key, _)| key.ends_with(".expert_count"))
                .and_then(|(_, value)| value.as_u64())
        })
        .is_some_and(|experts| experts > 1)
}

/// Decide backend, device, layer count and profile from the probe report
/// (`ProbeReport::to_json`), the GGUF inspection and the model size.
pub fn decide(
    report: &Value,
    model: &Value,
    model_bytes: u64,
    requested: BackendKind,
    requested_device: Option<&str>,
) -> Result<RunPlan> {
    let mut reasons = Vec::new();
    let caps = &report["capabilities"];
    let has = |name: &str| caps[name] == true;
    let moe = is_sparse_moe(model);
    reasons.push(if moe {
        "model: sparse mixture-of-experts (expert_count > 1)".to_string()
    } else {
        "model: dense".to_string()
    });

    let devices: Vec<(String, u64)> = report["devices"]
        .as_array()
        .map(|list| {
            list.iter()
                .filter_map(|d| {
                    Some((
                        d["id"].as_str()?.to_string(),
                        d["free_mb"].as_u64().unwrap_or(0),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    // Integrated GPUs advertise shared system RAM as free VRAM (a desktop
    // Ryzen iGPU reported 16 GB, a laptop one 7.7 GB) and would outrank the
    // real card; they are chosen only when no discrete device exists.
    let integrated: std::collections::HashSet<String> = report["devices"]
        .as_array()
        .map(|list| {
            list.iter()
                .filter(|d| is_integrated_gpu(d["name"].as_str().unwrap_or("")))
                .filter_map(|d| d["id"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let discrete = |id: &str| !integrated.contains(id);

    if requested == BackendKind::Cpu || devices.is_empty() {
        reasons.push(if requested == BackendKind::Cpu {
            "backend: CPU (requested)".to_string()
        } else {
            "backend: CPU (the engine enumerated no GPU)".to_string()
        });
        return Ok(RunPlan {
            backend: BackendKind::Cpu,
            device: None,
            gpu_layers: 0,
            profile: MemoryProfile::Standard,
            reasons,
            host_ram_cap_mib: None,
        });
    }

    // Backend: an explicit request wins; a sparse MoE prefers Vulkan (measured
    // 2026-11-04: SYCL was 12 % slower and nondeterministic on the MoE path);
    // otherwise SYCL > Vulkan > CUDA, the probe's own order (SYCL won the 4B rows).
    let kinds: Vec<BackendKind> = devices
        .iter()
        .filter_map(|(id, _)| device_kind(id))
        .collect();
    let mut backend = if requested != BackendKind::Auto {
        requested
    } else if moe && kinds.contains(&BackendKind::Vulkan) {
        reasons.push(
            "backend: Vulkan for a MoE (SYCL MoE path measured slower and nondeterministic)"
                .to_string(),
        );
        BackendKind::Vulkan
    } else {
        // Dense: residency first, preference second. A backend whose best
        // device cannot hold the whole model must not win over one that can
        // (found 2026-11-04: SYCL0 with 3 GB free beat CUDA0 with 14 GB free
        // for a 2.5 GB model and would have been served tiered).
        let dense_mib = model_bytes
            .div_ceil(MIB)
            .saturating_add(DENSE_RESIDENT_RESERVE_MIB);
        let order = [BackendKind::Sycl, BackendKind::Vulkan, BackendKind::Cuda];
        let resident = order
            .into_iter()
            .find(|kind| {
                devices.iter().any(|(id, free)| {
                    device_kind(id) == Some(*kind) && discrete(id) && *free >= dense_mib
                })
            })
            .or_else(|| {
                order.into_iter().find(|kind| {
                    devices
                        .iter()
                        .any(|(id, free)| device_kind(id) == Some(*kind) && *free >= dense_mib)
                })
            });
        match resident {
            Some(kind) => {
                reasons.push(format!(
                    "backend: {kind:?} (first of SYCL > Vulkan > CUDA whose device holds the whole model; SYCL won the dense control rows)"
                ));
                if kind == BackendKind::Sycl && kinds.contains(&BackendKind::Vulkan) {
                    // Measured 2026-11-04 on the Arc Pro B60: SYCL decode was the
                    // faster dense path but one 256-token repeat in three diverged.
                    // The speed default stands; the operator is told how to get
                    // the reproducible path until the divergence is bisected.
                    reasons.push(
                        "backend: SYCL output was not bit-stable across 256-token repeats on the Arc (2026-11-04); pass --backend vulkan when reproducible output matters more than speed"
                            .to_string(),
                    );
                }
                kind
            }
            None => {
                let kind = order
                    .into_iter()
                    .find(|kind| kinds.contains(kind))
                    .context("no Vulkan, SYCL or CUDA device enumerated")?;
                reasons.push(format!(
                    "backend: {kind:?} (no device holds the whole model; preference SYCL > Vulkan > CUDA, layers will be placed by --fit)"
                ));
                kind
            }
        }
    };

    let (device, free_mb) = if let Some(id) = requested_device {
        devices
            .iter()
            .find(|(d, _)| d.eq_ignore_ascii_case(id))
            .cloned()
            .with_context(|| format!("requested device {id} was not enumerated"))?
    } else {
        let of_backend = |want_discrete: bool| {
            devices
                .iter()
                .filter(|(id, _)| {
                    device_kind(id) == Some(backend) && (!want_discrete || discrete(id))
                })
                .max_by_key(|(_, free)| *free)
                .cloned()
        };
        let chosen = of_backend(true).or_else(|| of_backend(false));
        if chosen.as_ref().is_some_and(|(id, _)| !discrete(id)) {
            reasons.push(
                "device: only an integrated GPU is available; its free figure is shared system RAM"
                    .to_string(),
            );
        } else if devices
            .iter()
            .any(|(id, _)| device_kind(id) == Some(backend) && !discrete(id))
        {
            reasons.push("device: integrated GPU skipped in favour of a discrete one".to_string());
        }
        chosen.with_context(|| format!("no {backend:?} device enumerated"))?
    };
    // An explicit device names its backend: reconcile with Auto, refuse a
    // contradiction with an explicit backend (second finding of the G3 audit).
    if let Some(kind) = device_kind(&device) {
        if kind != backend {
            if requested == BackendKind::Auto {
                reasons.push(format!(
                    "backend: {kind:?} (taken from the requested device {device})"
                ));
                backend = kind;
            } else {
                bail!("requested device {device} is a {kind:?} device but the requested backend is {backend:?}");
            }
        }
    }
    reasons.push(if requested_device.is_some() {
        format!("device: {device} ({free_mb} MiB free, requested)")
    } else {
        format!("device: {device} ({free_mb} MiB free, largest of its backend)")
    });

    let model_mib = model_bytes.div_ceil(MIB);
    let (gpu_layers, profile) = if moe {
        if has("n_cpu_moe") && has("moe_cache_mib") {
            reasons.push("profile: gpu-moe-hot (plans host expert layers and a GPU expert cache from the headers)".to_string());
            (99, MemoryProfile::GpuMoeHot)
        } else if has("native_fit") {
            reasons.push("profile: ssd-vram-tiered (engine lacks --n-cpu-moe/--moe-cache-mib; native --fit places layers)".to_string());
            (0, MemoryProfile::SsdVramTiered)
        } else {
            bail!("engine advertises neither the MoE cache flags nor --fit; cannot place a MoE automatically")
        }
    } else if model_mib.saturating_add(DENSE_RESIDENT_RESERVE_MIB) <= free_mb {
        reasons.push(format!(
            "profile: standard, all layers on the GPU ({model_mib} MiB weights + {DENSE_RESIDENT_RESERVE_MIB} MiB reserve <= {free_mb} MiB free)"
        ));
        (99, MemoryProfile::Standard)
    } else if has("native_fit") {
        reasons.push(format!(
            "profile: ssd-vram-tiered ({model_mib} MiB weights do not fit {free_mb} MiB free with reserve; native --fit places layers)"
        ));
        (0, MemoryProfile::SsdVramTiered)
    } else {
        bail!("model does not fit the GPU and the engine lacks --fit")
    };

    Ok(RunPlan {
        backend,
        device: Some(device),
        gpu_layers,
        profile,
        reasons,
        host_ram_cap_mib: None,
    })
}

pub fn describe(plan: &RunPlan, server: &Path, model: &Path, context: u32) -> String {
    let mut out = String::new();
    out.push_str(&format!("engine : {}\n", server.display()));
    out.push_str(&format!("model  : {}\n", model.display()));
    out.push_str(&format!("context: {context}\n"));
    for reason in &plan.reasons {
        out.push_str(&format!("  - {reason}\n"));
    }
    if plan.backend == BackendKind::Cpu {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        out.push_str(&format!("  - cpu threads: {threads} (physical cores)\n"));
        if plan
            .reasons
            .iter()
            .any(|r| r.contains("expert_count > 1") || r.contains("sparse"))
        {
            if let Ok(mem) = crate::memory::observe(200) {
                if let Some(avail) = mem["physical_available_mib"].as_u64() {
                    let budget = avail.saturating_sub(1024);
                    out.push_str(&format!(
                        "  - cpu moe budget: {budget} MiB RAM for active experts\n"
                    ));
                }
            }
        }
    }
    out
}

/// After `decide` chose `gpu-moe-hot`, check the plan against the selected
/// device and the host, and fall back to the tiered profile when it cannot fit.
/// The tiered profile memory-maps the file and lets the engine's `--fit` place
/// layers, so a card or a host that cannot hold the hot plan still serves the
/// model (measured 2026-11-04: a 4 GB laptop at 15 tok/s). Returns the reason
/// when a fallback happened; the plan is left alone otherwise.
/// Default working-set cap for the engine when a hot plan keeps expert layers
/// in host RAM and the OS can cap (Windows). Measured 2026-11-09 on the B60,
/// IQ4_XS, 12 host layers, 4 GiB GPU expert cache: 51.7 tok/s at a 4 GiB cap vs
/// 50.8 uncapped, system free RAM 13.3 GB vs 1.3 GB; under a 12 GB RAM hog a
/// 2 GiB cap still held 47.7 tok/s. Owner rule: VRAM and the SSD first.
pub const DEFAULT_HOST_RAM_CAP_MIB: u64 = 4096;

pub fn fallback_if_hot_plan_cannot_fit(
    plan: &mut RunPlan,
    report: &Value,
    model: &Value,
    context: u32,
    host_available_mib: Option<u64>,
    cap_supported: bool,
) -> Option<String> {
    if plan.profile != MemoryProfile::GpuMoeHot {
        return None;
    }
    let tensors = &model["tensors"];
    let free = report["devices"]
        .as_array()
        .and_then(|list| {
            list.iter()
                .find(|d| d["id"].as_str() == plan.device.as_deref())
                .and_then(|d| d["free_mb"].as_u64())
        })
        .unwrap_or(0);
    let layers = tensors["expert_layers"].as_u64().unwrap_or(0);
    let (kv_mib, _) = MemoryProfile::kv_estimate_mib(&model["metadata"], u64::from(context));
    let reason = if tensors["sizes_complete"] != true {
        "hot plan needs complete tensor sizes and this file has an unknown tensor type".to_string()
    } else {
        match MemoryProfile::plan_hot_for_device(tensors, kv_mib, free, plan.device.as_deref()) {
            None => format!(
                "even with all {layers} expert layers in host RAM the dense weights, KV ({kv_mib} MiB at {context} ctx) and reserve exceed {free} MiB free on {}",
                plan.device.as_deref().unwrap_or("the device")
            ),
            Some(hot) => {
                let floor = crate::memory_profile::ram_floor_mib();
                let needed = floor.saturating_add(hot.host_expert_mib);
                let available = host_available_mib?;
                // Owner rule 2026-11-09: on a RAM-scarce desktop VRAM and the SSD
                // come first. Where the OS can cap the engine's working set, keep
                // the fast placement under a cap and let pages above it come back
                // from the model file: the default cap, or less when the host is
                // short. The tiered fallback is only for a host too small for the
                // smallest cap.
                if cap_supported {
                    let cap = DEFAULT_HOST_RAM_CAP_MIB.min(available.saturating_sub(floor));
                    if let Ok(cap) = crate::memory_profile::host_ram_cap_mib(cap) {
                        plan.host_ram_cap_mib = Some(cap);
                        let line = format!(
                            "host RAM cap: {cap} MiB on the engine's working set (default {DEFAULT_HOST_RAM_CAP_MIB} MiB or available minus the floor; hot plan keeps {} expert layers in host RAM, {available} MiB available); experts above the cap page back in from the model file; --host-ram-cap-mib overrides, 0 turns it off",
                            hot.cpu_expert_layers
                        );
                        plan.reasons.push(line.clone());
                        return Some(line);
                    }
                }
                if available >= needed {
                    return None;
                }
                if report["capabilities"]["moe_ram_mib"] == true {
                    if let Some(ram_mib) =
                        MemoryProfile::bounded_moe_ram_mib(available, hot.host_expert_mib)
                    {
                        let line = format!(
                            "experts beyond RAM: {} for {} host expert layers ({} MiB exceeds {available} MiB available RAM)",
                            crate::memory_profile::OversizeStore::current().describe(ram_mib),
                            hot.cpu_expert_layers, hot.host_expert_mib
                        );
                        plan.reasons.push(line.clone());
                        return Some(line);
                    }
                }
                format!(
                    "hot plan needs {needed} MiB of host RAM for {} expert layers and {available} MiB is available",
                    hot.cpu_expert_layers
                )
            }
        }
    };
    if report["capabilities"]["native_fit"] != true {
        plan.reasons.push(format!("profile: gpu-moe-hot cannot fit ({reason}) and the engine lacks --fit; the launch will refuse"));
        return None;
    }
    plan.profile = MemoryProfile::SsdVramTiered;
    plan.gpu_layers = 0;
    let line = format!(
        "profile: ssd-vram-tiered instead of gpu-moe-hot ({reason}); the file is memory-mapped and the engine's --fit places layers, experts page in from disk"
    );
    plan.reasons.push(line.clone());
    Some(line)
}

/// Names the engine gives integrated GPUs. Discrete cards carry a model number
/// ("Arc(TM) Pro B60", "Arc(TM) A770", "Radeon RX 7900 XT", "GeForce RTX 3050");
/// integrated parts do not ("AMD Radeon(TM) Graphics", "Intel(R) Arc(TM) Graphics",
/// "Intel(R) Iris(R) Xe Graphics", "Intel(R) UHD Graphics 770").
pub fn is_integrated_gpu(name: &str) -> bool {
    let n = name.trim();
    let lower = n.to_ascii_lowercase();
    if lower.contains("iris") || lower.contains("uhd graphics") || lower.contains("hd graphics") {
        return true;
    }
    // "AMD Radeon(TM) Graphics" / "AMD Radeon Graphics": no model token after "Radeon".
    if let Some(rest) = lower.split("radeon").nth(1) {
        let rest = rest.replace("(tm)", "").replace("graphics", "");
        if rest.trim().is_empty() {
            return true;
        }
    }
    // "Intel(R) Arc(TM) Graphics": no model token after "Arc".
    if let Some(rest) = lower.split("arc").nth(1) {
        let rest = rest.replace("(tm)", "").replace("graphics", "");
        if rest.trim().is_empty() {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(name: &str, total: u64, used: u64) -> OsAdapter {
        OsAdapter {
            name: name.to_string(),
            total_mib: total,
            used_mib: used,
        }
    }

    #[test]
    fn os_accounting_corrects_a_stale_engine_free_figure_per_card() {
        // Live machine 2026-11-04: the engine listed the Arc card as nearly empty while
        // another server held 19.2 GB of it; the RTX figures agreed within slack.
        let mut r = report(
            json!([{"id":"Vulkan0","name":"NVIDIA GeForce RTX 4060 Ti","total_mb":16107,"free_mb":14475},
                   {"id":"Vulkan1","name":"AMD Radeon(TM) Graphics","total_mb":15930,"free_mb":15376},
                   {"id":"Vulkan2","name":"Intel(R) Arc(TM) Pro B60 Graphics","total_mb":23894,"free_mb":23613}]),
            full_caps(),
        );
        let adapters = [
            os("Intel(R) Arc(TM) Pro B60 Graphics", 24382, 19199),
            os("NVIDIA GeForce RTX 4060 Ti", 16107, 1534),
            os("AMD Radeon(TM) Graphics", 486, 0),
        ];
        let notes = reconcile_free_with_os(&mut r, &adapters);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(notes[0].starts_with("device Vulkan2 (Intel(R) Arc(TM) Pro B60 Graphics): the engine reports 23613 MiB free but the OS accounts 19199 MiB in use of 24382; planning with 5183 MiB"));
        let arc = &r["devices"][2];
        assert_eq!(arc["free_mb"], 5183);
        assert_eq!(arc["engine_free_mb"], 23613);
        assert_eq!(arc["os_used_mb"], 19199);
        // Agreeing figures keep the engine's number and still record the OS pair.
        let rtx = &r["devices"][0];
        assert_eq!(rtx["free_mb"], 14475);
        assert!(rtx.get("engine_free_mb").is_none());
        assert_eq!(rtx["os_total_mb"], 16107);
        // The integrated GPU is untouched: its memory is shared system RAM.
        assert_eq!(r["devices"][1]["free_mb"], 15376);
        assert!(r["devices"][1].get("os_total_mb").is_none());
        // The corrected figure drives the choice: a 15 GB dense model now goes to the RTX.
        let plan = decide(&r, &dense(), 12_000 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.device.as_deref(), Some("Vulkan0"));
    }

    #[test]
    fn os_accounting_is_skipped_for_unknown_or_ambiguous_names() {
        let mut r = report(
            json!([{"id":"Vulkan0","name":"NVIDIA GeForce RTX 4060 Ti","total_mb":16107,"free_mb":14475},
                   {"id":"Vulkan1","name":"Some Other Card","total_mb":8000,"free_mb":7000}]),
            full_caps(),
        );
        // Two identical cards cannot be told apart by name: neither is corrected.
        let twins = [
            os("NVIDIA GeForce RTX 4060 Ti", 16107, 15000),
            os("NVIDIA GeForce RTX 4060 Ti", 16107, 100),
        ];
        assert!(reconcile_free_with_os(&mut r, &twins).is_empty());
        assert_eq!(r["devices"][0]["free_mb"], 14475);
        assert!(r["devices"][0].get("os_total_mb").is_none());
        assert_eq!(r["devices"][1]["free_mb"], 7000);
        // No adapters at all: nothing changes.
        assert!(reconcile_free_with_os(&mut r, &[]).is_empty());
    }

    fn report(devices: Value, caps: Value) -> Value {
        json!({"devices": devices, "capabilities": caps})
    }
    fn full_caps() -> Value {
        json!({"n_cpu_moe": true, "moe_cache_mib": true, "native_fit": true, "device": true})
    }
    fn moe() -> Value {
        json!({"metadata": {"qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8}})
    }
    fn dense() -> Value {
        json!({"metadata": {"general.architecture": "qwen3"}})
    }

    #[test]
    fn moe_prefers_vulkan_largest_free_device_and_hot_profile() {
        let r = report(
            json!([{"id":"SYCL0","free_mb":23000},{"id":"Vulkan0","free_mb":15000},{"id":"Vulkan2","free_mb":23600}]),
            full_caps(),
        );
        let plan = decide(&r, &moe(), 21_000 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.backend, BackendKind::Vulkan);
        assert_eq!(plan.device.as_deref(), Some("Vulkan2"));
        assert_eq!(plan.gpu_layers, 99);
        assert_eq!(plan.profile, MemoryProfile::GpuMoeHot);
    }

    #[test]
    fn dense_prefers_a_device_that_holds_the_whole_model_over_backend_order() {
        // Agent server holding the Arc: SYCL0 3 GB free, the NVIDIA card has 14 GB.
        let r = report(
            json!([{"id":"SYCL0","free_mb":3000},{"id":"CUDA0","free_mb":14000}]),
            full_caps(),
        );
        let plan = decide(&r, &dense(), 2_500 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.backend, BackendKind::Cuda);
        assert_eq!(plan.device.as_deref(), Some("CUDA0"));
        assert_eq!(plan.profile, MemoryProfile::Standard);
        // When no device holds it, the order still decides and --fit places layers.
        let r = report(
            json!([{"id":"SYCL0","free_mb":3000},{"id":"CUDA0","free_mb":4000}]),
            full_caps(),
        );
        let plan = decide(&r, &dense(), 20_000 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.backend, BackendKind::Sycl);
        assert_eq!(plan.profile, MemoryProfile::SsdVramTiered);
    }

    #[test]
    fn explicit_device_sets_backend_under_auto_and_refuses_a_contradiction() {
        let r = report(
            json!([{"id":"SYCL0","free_mb":23000},{"id":"CUDA0","free_mb":14000}]),
            full_caps(),
        );
        let plan = decide(&r, &dense(), 2_500 * MIB, BackendKind::Auto, Some("CUDA0")).unwrap();
        assert_eq!(plan.backend, BackendKind::Cuda);
        assert_eq!(plan.device.as_deref(), Some("CUDA0"));
        assert!(decide(&r, &dense(), 2_500 * MIB, BackendKind::Sycl, Some("CUDA0")).is_err());
    }

    #[test]
    fn integrated_gpu_names_are_recognised() {
        for name in [
            "AMD Radeon(TM) Graphics",
            "AMD Radeon Graphics",
            "Intel(R) Arc(TM) Graphics",
            "Intel(R) Iris(R) Xe Graphics",
            "Intel(R) UHD Graphics 770",
        ] {
            assert!(is_integrated_gpu(name), "{name}");
        }
        for name in [
            "Intel(R) Arc(TM) Pro B60 Graphics",
            "Intel(R) Arc(TM) A770 Graphics",
            "NVIDIA GeForce RTX 3050 Laptop GPU",
            "AMD Radeon RX 7900 XT",
            "Intel(R) Arc(TM) B580 Graphics",
        ] {
            assert!(!is_integrated_gpu(name), "{name}");
        }
    }

    #[test]
    fn integrated_gpu_is_chosen_only_when_no_discrete_device_exists() {
        // Laptop: iGPU with 7.7 GB of shared RAM beside a 4 GB RTX 3050.
        let laptop = report(
            json!([{"id":"Vulkan0","name":"AMD Radeon(TM) Graphics","free_mb":7700},
                   {"id":"Vulkan1","name":"NVIDIA GeForce RTX 3050 Laptop GPU","free_mb":3300}]),
            full_caps(),
        );
        let plan = decide(&laptop, &moe(), 13_000 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.device.as_deref(), Some("Vulkan1"));
        let plan = decide(&laptop, &dense(), 2_500 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.device.as_deref(), Some("Vulkan1"));
        // Desktop with the Arc busy: the Ryzen iGPU (16 GB shared) must not beat the RTX.
        let desktop = report(
            json!([{"id":"Vulkan0","name":"NVIDIA GeForce RTX 4060 Ti","free_mb":15339},
                   {"id":"Vulkan1","name":"AMD Radeon(TM) Graphics","free_mb":15376},
                   {"id":"Vulkan2","name":"Intel(R) Arc(TM) Pro B60 Graphics","free_mb":3146}]),
            full_caps(),
        );
        let plan = decide(&desktop, &moe(), 21_000 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.device.as_deref(), Some("Vulkan0"));
        // Only an integrated GPU: still usable, with the reason stated.
        let igpu_only = report(
            json!([{"id":"Vulkan0","name":"AMD Radeon(TM) Graphics","free_mb":7700}]),
            full_caps(),
        );
        let plan = decide(&igpu_only, &dense(), 2_500 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.device.as_deref(), Some("Vulkan0"));
        assert!(plan
            .reasons
            .iter()
            .any(|r| r.contains("only an integrated GPU")));
        // An explicit device is always honoured.
        let plan = decide(
            &laptop,
            &dense(),
            2_500 * MIB,
            BackendKind::Auto,
            Some("Vulkan0"),
        )
        .unwrap();
        assert_eq!(plan.device.as_deref(), Some("Vulkan0"));
    }

    fn small_moe() -> Value {
        // IQ2_S cut shape: 12,700 MiB total, 10,400 MiB of experts over 41 layers.
        json!({"metadata": {"qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8},
               "tensors": {"sizes_complete": true, "weight_bytes": 12_700 * MIB,
                           "expert_bytes": 10_400 * MIB, "expert_layers": 41}})
    }

    #[test]
    fn hot_plan_falls_back_to_tiered_when_the_card_or_the_host_cannot_hold_it() {
        // The fixture has no attention geometry, so the KV estimate is the 2 GiB
        // fallback; 6,000 MiB free holds the dense part plus KV plus reserve.
        let r = report(
            json!([{"id":"Vulkan1","name":"NVIDIA GeForce RTX 3050 Laptop GPU","free_mb":6000}]),
            full_caps(),
        );
        // Host too small for ~40 expert layers (needs ~12 GB): fall back.
        let mut plan = decide(&r, &small_moe(), 12_700 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.profile, MemoryProfile::GpuMoeHot);
        let why =
            fallback_if_hot_plan_cannot_fit(&mut plan, &r, &small_moe(), 2048, Some(8_300), false);
        assert!(why.is_some(), "expected a fallback");
        assert_eq!(plan.profile, MemoryProfile::SsdVramTiered);
        assert_eq!(plan.gpu_layers, 0);
        assert!(plan
            .reasons
            .last()
            .unwrap()
            .contains("ssd-vram-tiered instead of gpu-moe-hot"));
        // Card too small even for the dense part: fall back too.
        let tiny = report(
            json!([{"id":"Vulkan1","name":"NVIDIA GeForce RTX 3050 Laptop GPU","free_mb":2000}]),
            full_caps(),
        );
        let mut plan = decide(&tiny, &small_moe(), 12_700 * MIB, BackendKind::Auto, None).unwrap();
        assert!(fallback_if_hot_plan_cannot_fit(
            &mut plan,
            &tiny,
            &small_moe(),
            2048,
            Some(30_000),
            false
        )
        .is_some());
        // Enough host RAM: the hot plan stays.
        let mut plan = decide(&r, &small_moe(), 12_700 * MIB, BackendKind::Auto, None).unwrap();
        assert!(fallback_if_hot_plan_cannot_fit(
            &mut plan,
            &r,
            &small_moe(),
            2048,
            Some(16_000),
            false
        )
        .is_none());
        assert_eq!(plan.profile, MemoryProfile::GpuMoeHot);
        // Without --fit the plan is left for the launch to refuse, with the reason recorded.
        let no_fit = report(
            json!([{"id":"Vulkan1","name":"NVIDIA GeForce RTX 3050 Laptop GPU","free_mb":6000}]),
            json!({"n_cpu_moe": true, "moe_cache_mib": true, "native_fit": false, "device": true}),
        );
        let mut plan =
            decide(&no_fit, &small_moe(), 12_700 * MIB, BackendKind::Auto, None).unwrap();
        assert!(fallback_if_hot_plan_cannot_fit(
            &mut plan,
            &no_fit,
            &small_moe(),
            2048,
            Some(8_300),
            false
        )
        .is_none());
        assert_eq!(plan.profile, MemoryProfile::GpuMoeHot);
        assert!(plan.reasons.last().unwrap().contains("lacks --fit"));
    }

    #[test]
    fn sycl_dense_default_carries_the_determinism_note_when_vulkan_exists() {
        let both = report(
            json!([{"id":"SYCL0","free_mb":23000},{"id":"Vulkan2","free_mb":23600}]),
            full_caps(),
        );
        let plan = decide(&both, &dense(), 2_500 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(plan.backend, BackendKind::Sycl);
        assert!(plan
            .reasons
            .iter()
            .any(|r| r.contains("not bit-stable") && r.contains("--backend vulkan")));
        // No Vulkan device: nothing to point at, no note.
        let only = report(json!([{"id":"SYCL0","free_mb":23000}]), full_caps());
        let plan = decide(&only, &dense(), 2_500 * MIB, BackendKind::Auto, None).unwrap();
        assert!(!plan.reasons.iter().any(|r| r.contains("not bit-stable")));
    }

    #[test]
    fn hot_plan_gets_the_default_host_ram_cap_when_the_os_can_cap() {
        let r = report(
            json!([{"id":"Vulkan1","name":"NVIDIA GeForce RTX 3050 Laptop GPU","free_mb":6000}]),
            full_caps(),
        );
        let floor = crate::memory_profile::ram_floor_mib();
        // Plenty of host RAM: the default 4 GiB cap still applies (owner rule:
        // VRAM and the SSD first; measured 0 % decode cost at 4 GiB).
        let mut plan = decide(&r, &small_moe(), 12_700 * MIB, BackendKind::Auto, None).unwrap();
        let why =
            fallback_if_hot_plan_cannot_fit(&mut plan, &r, &small_moe(), 2048, Some(30_000), true);
        assert!(why.is_some(), "expected the default cap");
        assert_eq!(plan.profile, MemoryProfile::GpuMoeHot);
        assert_eq!(plan.gpu_layers, 99);
        assert_eq!(plan.host_ram_cap_mib, Some(DEFAULT_HOST_RAM_CAP_MIB));
        assert!(plan.reasons.last().unwrap().contains("host RAM cap"));
        // Short host RAM: the cap shrinks to available minus the floor (still at
        // least floor + 1 GiB) and the fast placement stays instead of the tiered fallback.
        let mut plan = decide(&r, &small_moe(), 12_700 * MIB, BackendKind::Auto, None).unwrap();
        fallback_if_hot_plan_cannot_fit(
            &mut plan,
            &r,
            &small_moe(),
            2048,
            Some(floor + 3_500),
            true,
        )
        .unwrap();
        assert_eq!(plan.profile, MemoryProfile::GpuMoeHot);
        assert_eq!(plan.host_ram_cap_mib, Some(3_500));
        // Too little host RAM even for the smallest cap: the tiered fallback stays.
        let mut plan = decide(&r, &small_moe(), 12_700 * MIB, BackendKind::Auto, None).unwrap();
        fallback_if_hot_plan_cannot_fit(&mut plan, &r, &small_moe(), 2048, Some(floor + 500), true)
            .unwrap();
        assert_eq!(plan.profile, MemoryProfile::SsdVramTiered);
        assert_eq!(plan.host_ram_cap_mib, None);
        // Host RAM unknown: no cap is invented, the plan is left alone.
        let mut plan = decide(&r, &small_moe(), 12_700 * MIB, BackendKind::Auto, None).unwrap();
        assert!(
            fallback_if_hot_plan_cannot_fit(&mut plan, &r, &small_moe(), 2048, None, true)
                .is_none()
        );
        assert_eq!(plan.host_ram_cap_mib, None);
        // The OS cannot cap: the old behaviour, untouched.
        let mut plan = decide(&r, &small_moe(), 12_700 * MIB, BackendKind::Auto, None).unwrap();
        assert!(fallback_if_hot_plan_cannot_fit(
            &mut plan,
            &r,
            &small_moe(),
            2048,
            Some(30_000),
            false
        )
        .is_none());
        assert_eq!(plan.host_ram_cap_mib, None);
    }

    #[test]
    fn dense_fits_resident_otherwise_tiered() {
        let r = report(json!([{"id":"SYCL0","free_mb":23600}]), full_caps());
        let small = decide(&r, &dense(), 2_600 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(small.backend, BackendKind::Sycl);
        assert_eq!(
            (small.gpu_layers, small.profile),
            (99, MemoryProfile::Standard)
        );
        let big = decide(&r, &dense(), 30_000 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(
            (big.gpu_layers, big.profile),
            (0, MemoryProfile::SsdVramTiered)
        );
    }

    #[test]
    fn cpu_when_requested_or_no_gpu() {
        let r = report(json!([]), full_caps());
        let plan = decide(&r, &dense(), 2_600 * MIB, BackendKind::Auto, None).unwrap();
        assert_eq!(
            (plan.backend, plan.gpu_layers, plan.device),
            (BackendKind::Cpu, 0, None)
        );
        let r = report(json!([{"id":"Vulkan0","free_mb":16000}]), full_caps());
        let plan = decide(&r, &moe(), 21_000 * MIB, BackendKind::Cpu, None).unwrap();
        assert_eq!(plan.profile, MemoryProfile::Standard);
        assert_eq!(plan.gpu_layers, 0);
    }

    #[test]
    fn explicit_backend_and_device_are_honoured_and_moe_falls_back_to_fit() {
        let r = report(
            json!([{"id":"SYCL0","free_mb":23000},{"id":"Vulkan2","free_mb":23600}]),
            json!({"native_fit": true, "device": true}),
        );
        let plan = decide(&r, &moe(), 21_000 * MIB, BackendKind::Sycl, Some("SYCL0")).unwrap();
        assert_eq!(plan.backend, BackendKind::Sycl);
        assert_eq!(plan.device.as_deref(), Some("SYCL0"));
        assert_eq!(
            (plan.gpu_layers, plan.profile),
            (0, MemoryProfile::SsdVramTiered)
        );
        assert!(decide(&r, &moe(), 21_000 * MIB, BackendKind::Auto, Some("CUDA0")).is_err());
        let none = report(
            json!([{"id":"Vulkan2","free_mb":23600}]),
            json!({"device": true}),
        );
        assert!(decide(&none, &moe(), 21_000 * MIB, BackendKind::Auto, None).is_err());
    }

    #[test]
    fn locate_server_refuses_a_bad_env_path() {
        std::env::set_var("TWAROK_SERVER", "Z:\\definitely\\missing\\llama-server.exe");
        assert!(locate_server(None).is_err());
        std::env::remove_var("TWAROK_SERVER");
        let explicit = locate_server(Some(PathBuf::from("x"))).unwrap();
        assert_eq!(explicit, PathBuf::from("x"));
    }
}
