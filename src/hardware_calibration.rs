//! Pure-Rust hardware calibration, filesystem penalty detection, fit math, and
//! optional live A/B sweep tuning (`twarok calibrate`, inspired by Strata `--calibrate`,
//! Basalt `basalt-probe`, and FreeToken `ft bench bw`).
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::{fs, path::Path, time::Instant};

const MIB: u64 = 1024 * 1024;

#[derive(Clone, Debug)]
pub struct FsInfo {
    pub mount_point: String,
    pub fs_type: String,
    pub is_fuse_ntfs: bool,
}

#[cfg(target_os = "linux")]
pub fn detect_mount_fs(target: &Path) -> Option<FsInfo> {
    let abs = fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
    let mounts = fs::read_to_string("/proc/mounts").ok()?;
    let mut best: Option<(usize, String, String)> = None;
    for line in mounts.lines() {
        let mut cols = line.split_whitespace();
        let _dev = cols.next()?;
        let mnt = cols.next()?;
        let fstype = cols.next()?;
        let mnt_path = Path::new(mnt);
        if abs.starts_with(mnt_path) {
            let len = mnt.len();
            if best.as_ref().is_none_or(|(b, _, _)| len > *b) {
                best = Some((len, mnt.to_string(), fstype.to_string()));
            }
        }
    }
    best.map(|(_, mount_point, fs_type)| {
        let lower = fs_type.to_ascii_lowercase();
        let is_fuse_ntfs = lower == "fuseblk" || lower.contains("ntfs-3g");
        FsInfo {
            mount_point,
            fs_type,
            is_fuse_ntfs,
        }
    })
}

#[cfg(not(target_os = "linux"))]
pub fn detect_mount_fs(_target: &Path) -> Option<FsInfo> {
    None
}

#[derive(Clone, Debug)]
pub struct FitEstimate {
    pub weight_mib: u64,
    pub expert_mib: u64,
    pub expert_layers: u64,
    pub active_mb_per_token: f64,
    pub estimated_vram_slots_mib: u64,
    pub recommended_ram_mib: u64,
    pub estimated_resident_pct: f64,
    pub estimated_ssd_miss_mb_per_token: f64,
    pub regime: &'static str,
    pub guidance: String,
}

pub fn estimate_fit(
    inspected: &Value,
    free_vram_mib: u64,
    avail_ram_mib: u64,
    context_tokens: u32,
    fs_info: Option<&FsInfo>,
) -> FitEstimate {
    let tensors = &inspected["tensors"];
    let meta = &inspected["metadata"];
    let arch = meta["general.architecture"].as_str().unwrap_or("unknown");

    let weight_mib = tensors["weight_bytes"].as_u64().unwrap_or(0).div_ceil(MIB);
    let expert_mib = tensors["expert_bytes"].as_u64().unwrap_or(0).div_ceil(MIB);
    let expert_layers = tensors["expert_layers"].as_u64().unwrap_or(0);
    let dense_mib = weight_mib.saturating_sub(expert_mib);

    let n_expert = meta[format!("{arch}.expert_count")]
        .as_u64()
        .unwrap_or(1)
        .max(1);
    let n_used = meta[format!("{arch}.expert_used_count")]
        .as_u64()
        .unwrap_or(1)
        .max(1);
    let has_nextn = meta[format!("{arch}.nextn_predict_layers")]
        .as_u64()
        .unwrap_or(0)
        > 0;

    let active_mb_per_token = if expert_layers > 0 {
        (tensors["expert_bytes"].as_u64().unwrap_or(0) as f64 / (1024.0 * 1024.0))
            * (n_used as f64 / n_expert as f64)
    } else {
        0.0
    };

    let (kv_mib, _) =
        crate::memory_profile::MemoryProfile::kv_estimate_mib(meta, u64::from(context_tokens));
    let reserve_mib = crate::memory_profile::hot_gpu_reserve_mib(free_vram_mib);
    let vram_left = free_vram_mib.saturating_sub(dense_mib + kv_mib + reserve_mib);
    let estimated_vram_slots_mib = if expert_mib > 0 {
        vram_left.min(expert_mib)
    } else {
        0
    };

    let recommended_ram_mib =
        crate::memory_profile::MemoryProfile::bounded_moe_ram_mib(avail_ram_mib, expert_mib)
            .unwrap_or(0);
    // Experts that fit in free RAM stay there in the OS file cache with no arena at all; counting
    // them as absent made a 16 GB expert pool on a 46 GB machine look like a disk-streamed model.
    let experts_fit_ram = expert_mib > 0
        && avail_ram_mib >= crate::memory_profile::ram_floor_mib().saturating_add(expert_mib);
    let ram_resident_mib = if experts_fit_ram {
        expert_mib
    } else {
        recommended_ram_mib
    };

    let resident_mib = estimated_vram_slots_mib
        .saturating_add(ram_resident_mib)
        .min(expert_mib);
    let estimated_resident_pct = if expert_mib > 0 {
        (resident_mib as f64 / expert_mib as f64) * 100.0
    } else {
        100.0
    };

    // Real MoE routing skew typically puts ~80-85% of traffic on the hottest ~55% of experts;
    // when < 100% resident, assume conservative residual cold miss fraction.
    let miss_fraction = if expert_mib == 0 || resident_mib >= expert_mib {
        0.0
    } else {
        let cold_share = 1.0 - (resident_mib as f64 / expert_mib as f64);
        (cold_share * 0.42).clamp(0.01, 0.85)
    };
    let estimated_ssd_miss_mb_per_token = active_mb_per_token * miss_fraction;

    let regime = if expert_mib == 0 {
        if weight_mib <= free_vram_mib {
            "vram-resident"
        } else {
            "host-spill"
        }
    } else if resident_mib >= expert_mib {
        "ram-vram-resident"
    } else if estimated_resident_pct >= 30.0 {
        "tiered-ssd-spill"
    } else {
        "heavy-ssd-stream"
    };

    let mut notes = Vec::new();
    if has_nextn {
        notes.push("MTP/NextN weights present (--spec-type draft-mtp supported).".to_string());
    }
    if miss_fraction > 0.0 {
        notes.push(format!(
            "{resident_mib} / {expert_mib} MiB experts fit VRAM+Tier-2 RAM ({estimated_resident_pct:.1}%): expect ~{estimated_ssd_miss_mb_per_token:.0} MB/tok cold SSD reads; use --moe-cache-route-j 4, batching, or an <= {} MiB quant to keep decode SSD-free.",
            free_vram_mib.saturating_add(avail_ram_mib).saturating_sub(dense_mib + kv_mib + 4096)
        ));
    }
    if let Some(fs) = fs_info {
        if fs.is_fuse_ntfs && miss_fraction > 0.0 {
            notes.push(format!(
                "Mount {} uses '{}' (FUSE NTFS-3g), which caps random 64 KiB reads far below native ext4/xfs/ntfs3.",
                fs.mount_point, fs.fs_type
            ));
        }
    }

    FitEstimate {
        weight_mib,
        expert_mib,
        expert_layers,
        active_mb_per_token,
        estimated_vram_slots_mib,
        recommended_ram_mib,
        estimated_resident_pct,
        estimated_ssd_miss_mb_per_token,
        regime,
        guidance: notes.join(" "),
    }
}

pub async fn probe_hardware_and_fit(
    model: &Path,
    server: Option<&Path>,
    context_tokens: u32,
    output: Option<&Path>,
) -> Result<Value> {
    let inspected = crate::gguf::inspect(model)?;
    let fs_info = detect_mount_fs(model);
    let mem = crate::memory::observe(200)?;
    let avail_ram_mib = mem["physical_available_mib"].as_u64().unwrap_or(0);

    // Pick largest shard of split GGUF (shard 1 is often small metadata-only) for bounded read probe.
    let shards = crate::gguf::split_shard_paths(model).unwrap_or_default();
    let probe_target = shards
        .iter()
        .max_by_key(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .cloned()
        .unwrap_or_else(|| model.to_path_buf());
    let file_len = fs::metadata(&probe_target)
        .with_context(|| format!("inspecting {}", probe_target.display()))?
        .len();

    let seq_bytes = (64 * MIB).min(file_len);
    let seq_spans = [crate::expert_io::ReadSpan {
        offset: 0,
        bytes: seq_bytes,
    }];
    let io_seq = crate::expert_io::probe(
        &probe_target,
        &seq_spans,
        crate::expert_io::IoConfig {
            chunk_bytes: 2 * 1024 * 1024,
            workers: 4,
            budget_bytes: 16 * 1024 * 1024,
            unbuffered: false,
            volume_read_bytes: None,
        },
    )?;

    let rand_count = 64_u64.min((file_len / (64 * 1024)).max(1));
    let stride = (file_len / rand_count.max(1)).max(64 * 1024);
    let rand_spans: Vec<_> = (0..rand_count)
        .filter_map(|i| {
            let off = i.saturating_mul(stride);
            if off.saturating_add(64 * 1024) <= file_len {
                Some(crate::expert_io::ReadSpan {
                    offset: off,
                    bytes: 64 * 1024,
                })
            } else {
                None
            }
        })
        .collect();
    let io_rand = if rand_spans.is_empty() {
        io_seq.clone()
    } else {
        crate::expert_io::probe(
            &probe_target,
            &rand_spans,
            crate::expert_io::IoConfig {
                chunk_bytes: 64 * 1024,
                workers: 4,
                budget_bytes: 16 * 1024 * 1024,
                unbuffered: false,
                volume_read_bytes: None,
            },
        )?
    };

    let (probe_report, free_vram_mib, cpu_share_hint) = if let Some(srv) = server {
        let report_json = crate::native_backend_probe::probe_server_binary(srv)
            .await?
            .to_json();
        let best_free = report_json["devices"]
            .as_array()
            .and_then(|arr| arr.iter().filter_map(|d| d["free_mb"].as_u64()).max())
            .unwrap_or(0);
        // If disk bandwidth is FUSE-limited (< 500 MB/s), avoid flooding CPU with uncached
        // mmap misses; with resident/fast NVMe, recommend a balanced 0.25 hybrid split when supported.
        let rand_mbps = io_rand["throughput_mib_s"].as_f64().unwrap_or(0.0);
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let share = if rand_mbps > 500.0 && cores >= 8 {
            0.25
        } else {
            0.0
        };
        (Some(report_json), best_free, share)
    } else {
        (None, 0, 0.0)
    };

    let fit = estimate_fit(
        &inspected,
        free_vram_mib,
        avail_ram_mib,
        context_tokens,
        fs_info.as_ref(),
    );
    let has_nextn = inspected["metadata"].as_object().is_some_and(|m| {
        m.iter()
            .any(|(k, v)| k.ends_with(".nextn_predict_layers") && v.as_u64().unwrap_or(0) > 0)
    });

    let disk_paged = fit.estimated_ssd_miss_mb_per_token > 50.0;
    let mut rec_args = vec![
        "--spec-adaptive".to_string(),
        "--spec-type".to_string(),
        crate::serving::auto_spec_type(has_nextn).to_string(),
    ];
    if disk_paged {
        let (j, m) = crate::serving::SpeedMode::Balanced
            .cache_route()
            .unwrap_or((4, 32));
        rec_args.push("--moe-cache-route-j".into());
        rec_args.push(j.to_string());
        rec_args.push("--moe-cache-route-m".into());
        rec_args.push(m.to_string());
    }

    let report = json!({
        "schema": "twarok.calibrate.v1",
        "model": model.display().to_string(),
        "probed_shard": probe_target.display().to_string(),
        "filesystem": fs_info.as_ref().map(|f| json!({
            "mount": f.mount_point,
            "type": f.fs_type,
            "fuse_ntfs_penalty": f.is_fuse_ntfs,
        })),
        "storage_io": {
            "seq_2m_4t_mib_s": io_seq["throughput_mib_s"],
            "rand_64k_4t_mib_s": io_rand["throughput_mib_s"],
        },
        "host_memory": mem,
        "gpu_probe": probe_report,
        "fit_estimate": {
            "weight_mib": fit.weight_mib,
            "expert_mib": fit.expert_mib,
            "expert_layers": fit.expert_layers,
            "active_mb_per_token": fit.active_mb_per_token,
            "vram_expert_cache_mib": fit.estimated_vram_slots_mib,
            "recommended_moe_ram_mib": fit.recommended_ram_mib,
            "estimated_resident_pct": fit.estimated_resident_pct,
            "estimated_ssd_miss_mb_per_token": fit.estimated_ssd_miss_mb_per_token,
            "regime": fit.regime,
            "guidance": fit.guidance,
        },
        "recommendations": {
            "suggested_cpu_share": cpu_share_hint,
            "has_nextn_mtp": has_nextn,
            "flags": rec_args,
        }
    });

    if let Some(out_path) = output {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let tmp = out_path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_string_pretty(&report)?)?;
        fs::rename(&tmp, out_path)?;
    }

    Ok(report)
}

/// Optional live calibration against an already-running loopback OpenAI server
/// to measure baseline decode tok/s cleanly with the calibrated prompt set.
pub async fn quick_live_check(url: &str, model: &str, timeout_seconds: u64) -> Result<Value> {
    let t0 = Instant::now();
    let res = crate::model_evaluation::run(crate::model_evaluation::EvalOptions {
        url: url.to_string(),
        model: model.to_string(),
        max_tokens: 48,
        concurrency: 2,
        timeout_seconds,
        pid: None,
    })
    .await?;
    Ok(json!({
        "wall_seconds": t0.elapsed().as_secs_f64(),
        "eval": res,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_estimator_identifies_ssd_spill_for_71g_model_on_46g_box() {
        let inspected = json!({
            "metadata": {
                "general.architecture": "qwen35moe",
                "qwen35moe.expert_count": 256,
                "qwen35moe.expert_used_count": 8,
                "qwen35moe.nextn_predict_layers": 1,
                "qwen35moe.block_count": 49,
                "qwen35moe.attention.head_count_kv": 2,
                "qwen35moe.attention.key_length": 256,
                "qwen35moe.attention.value_length": 256,
            },
            "tensors": {
                "weight_bytes": 69_517_039_616_u64,
                "expert_bytes": 62_813_896_704_u64,
                "expert_layers": 48,
                "sizes_complete": true,
            }
        });
        let fs = FsInfo {
            mount_point: "/mnt/data".into(),
            fs_type: "fuseblk".into(),
            is_fuse_ntfs: true,
        };
        let fit = estimate_fit(&inspected, 15_500, 31_000, 8192, Some(&fs));
        assert_eq!(fit.regime, "tiered-ssd-spill");
        assert!(fit.active_mb_per_token > 1500.0);
        assert!(fit.guidance.contains("fuseblk"));
        assert!(fit.guidance.contains("MTP/NextN"));

        // the same experts on a machine with RAM to hold them all are not a disk-streamed model
        let roomy = estimate_fit(&inspected, 15_500, 400_000, 8192, Some(&fs));
        assert_eq!(roomy.regime, "ram-vram-resident");
        assert_eq!(roomy.estimated_ssd_miss_mb_per_token, 0.0);
    }
}
