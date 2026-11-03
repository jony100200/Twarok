//! Opt-in local SSD-mmap and GPU-memory launch profiles.
//! This module never schedules remote nodes, stages files or controls existing models.
use anyhow::{bail, ensure, Context, Result};
use clap::ValueEnum;
use serde_json::{json, Value};
use std::ffi::OsString;

const MIB: u64 = 1024 * 1024;
const RAM_RESERVE_MIB: u64 = 4096;
// Allow mmap+VRAM offload without assuming the full model is resident in RAM,
// but leave bounded staging capacity for this model on a busy 32 GiB desktop.
const MAX_STAGING_MIB: u64 = 4096;
const COMMIT_RESERVE_MIB: u64 = 3072;
const VRAM_RESERVE_MIB: u64 = 1024;
const MIN_GPU_WORK_MIB: u64 = 512;
// Keep room for dense layers, KV, graph buffers and driver overhead before
// giving any of the *currently free* GPU memory to an optional expert cache.
const MOE_CACHE_GPU_FLOOR_MIB: u64 = 6144;
const MOE_CACHE_MIN_MIB: u64 = 256;
const MOE_CACHE_MAX_MIB: u64 = 2048;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum MemoryProfile {
    #[default]
    Standard,
    /// SSD-friendly mmap weights and VRAM-backed f16->q8 KV; no host-buffer override.
    SsdVram,
    /// Same options plus an experimental native host-buffer bypass.
    SsdVramNoHost,
    /// SSD-mapped weights with native automatic GPU/CPU fit for oversized GGUFs.
    SsdVramTiered,
    /// CPU-backed MoE experts with a bounded, native adaptive GPU hot-expert cache.
    SsdVramMoeCache,
}

impl MemoryProfile {
    /// Conservative admission for an explicitly owned local smoke run.
    /// Never assumes that spare GPU memory can substitute for process RAM.
    pub fn smoke_headroom(model_bytes: u64, profile: Self) -> Result<Value> {
        let reading = crate::memory::observe(200)?;
        if profile.native_auto_fit() {
            Self::validate_pressure_for_profile(&reading, model_bytes.div_ceil(MIB), profile)?;
        } else {
            Self::validate_pressure(&reading, model_bytes.div_ceil(MIB))?;
        }
        Ok(reading)
    }

    pub fn native_auto_fit(self) -> bool {
        matches!(self, Self::SsdVramTiered | Self::SsdVramMoeCache)
    }

    pub fn native_moe_cache(self) -> bool {
        self == Self::SsdVramMoeCache
    }

    fn moe_cache_budget_mib(free_mib: u64) -> Option<u64> {
        let budget = free_mib.saturating_sub(MOE_CACHE_GPU_FLOOR_MIB) / 4;
        (budget >= MOE_CACHE_MIN_MIB).then(|| budget.min(MOE_CACHE_MAX_MIB))
    }

    fn moe_metadata(evidence: &Value) -> Result<(u64, u64)> {
        let meta = evidence["model"]["metadata"]
            .as_object()
            .context("MoE profile requires GGUF model metadata")?;
        let count = |suffix: &str| {
            meta.iter()
                .find(|(key, _)| key.ends_with(suffix))
                .and_then(|(_, value)| value.as_u64())
        };
        let total = count(".expert_count").context("MoE profile requires GGUF expert_count")?;
        let active =
            count(".expert_used_count").context("MoE profile requires GGUF expert_used_count")?;
        ensure!(
            total > 1 && active > 0 && active < total && total <= 4096,
            "MoE profile requires valid sparse expert metadata"
        );
        Ok((total, active))
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::SsdVram => "ssd-vram",
            Self::SsdVramNoHost => "ssd-vram-no-host",
            Self::SsdVramTiered => "ssd-vram-tiered",
            Self::SsdVramMoeCache => "ssd-vram-moe-cache",
        }
    }

    pub fn active(self) -> bool {
        self != Self::Standard
    }

    fn flags(self) -> Vec<(&'static str, Option<&'static str>, &'static str)> {
        if !self.active() {
            return Vec::new();
        }
        let mut flags = vec![
            ("--load-mode", Some("mmap"), "load_mode"),
            ("--lazy-mode", Some("auto"), "lazy_mode"),
            ("--cache-ram", Some("0"), "cache_ram"),
            ("--cache-type-k", Some("q8_0"), "cache_type_k"),
            ("--cache-type-v", Some("q8_0"), "cache_type_v"),
            ("--flash-attn", Some("on"), "flash_attn"),
            ("--kv-offload", None, "kv_offload"),
            ("--parallel", Some("1"), "parallel"),
        ];
        if self == Self::SsdVramNoHost {
            flags.push(("--no-host", None, "no_host"));
        }
        if self.native_auto_fit() {
            flags.extend([
                ("--fit", Some("on"), "native_fit"),
                ("--fit-target", Some("1024"), "native_fit"),
            ]);
        }
        if self.native_moe_cache() {
            flags.push(("--cpu-moe", None, "cpu_moe"));
        }
        flags
    }

    fn launch_args(self, moe_cache_mib: Option<u64>) -> Vec<OsString> {
        let mut args: Vec<OsString> = self
            .flags()
            .into_iter()
            .flat_map(|(flag, value, _)| {
                std::iter::once(OsString::from(flag)).chain(value.map(OsString::from))
            })
            .collect();
        if self.native_moe_cache() {
            if let Some(mib) = moe_cache_mib {
                args.extend([
                    OsString::from("--moe-cache-mib"),
                    OsString::from(mib.to_string()),
                ]);
            }
        }
        args
    }

    /// The native process is still the only actor that allocates VRAM.
    /// This verifies advertised flags and conservative available capacity.
    /// Neither backend-reported free VRAM nor the OS snapshot attests SSD speed,
    /// a named GPU allocation, or the absence of driver-shared system memory.
    pub async fn prepare(self, evidence: &Value, model_bytes: u64) -> Result<ProfileLaunch> {
        if !self.active() {
            return Ok(ProfileLaunch {
                args: Vec::new(),
                receipt: Value::Null,
            });
        }
        for (flag, _, capability) in self.flags() {
            ensure!(
                evidence["backend"]["capabilities"][capability] == true,
                "selected native backend does not advertise required profile flag {flag}"
            );
        }
        let (moe_experts, moe_active) = if self.native_moe_cache() {
            ensure!(
                evidence["backend"]["capabilities"]["moe_cache_mib"] == true,
                "selected native backend does not advertise --moe-cache-mib"
            );
            let (total, active) = Self::moe_metadata(evidence)?;
            (Some(total), Some(active))
        } else {
            (None, None)
        };
        if self.native_auto_fit() {
            ensure!(
                evidence["gpu_layers"].as_u64() == Some(0),
                "tiered profile requires --gpu-layers 0 (native fit selects GPU layers)"
            );
        } else {
            ensure!(
                evidence["gpu_layers"].as_u64().is_some_and(|n| n > 0),
                "SSD-VRAM profile requires explicitly requested positive GPU layers"
            );
        }
        let device = evidence["selected_device"]
            .as_str()
            .context("SSD-VRAM profile requires an enumerated GPU device")?;
        let devices = evidence["backend"]["devices"]
            .as_array()
            .context("SSD-VRAM profile requires native GPU inventory")?;
        let gpu = devices
            .iter()
            .find(|d| d["id"].as_str() == Some(device))
            .context("selected native GPU not present in the latest inventory")?;
        let free = gpu["free_mb"]
            .as_u64()
            .context("selected native GPU free VRAM cannot be measured")?;
        let model_mib = model_bytes.div_ceil(MIB);
        let gpu_minimum = if self.native_auto_fit() {
            VRAM_RESERVE_MIB + MIN_GPU_WORK_MIB
        } else {
            model_mib.saturating_add(VRAM_RESERVE_MIB)
        };
        ensure!(
            free >= gpu_minimum,
            "selected native GPU has insufficient free VRAM for the requested memory profile"
        );
        let moe_cache_mib = if self.native_moe_cache() {
            Some(Self::moe_cache_budget_mib(free)
                .context("MoE cache refused: selected GPU has insufficient spare VRAM for a safe cache budget")?)
        } else {
            None
        };

        let pressure = crate::memory::observe(200)?;
        Self::validate_pressure_for_profile(&pressure, model_mib, self)?;
        let args = self.launch_args(moe_cache_mib);
        Ok(ProfileLaunch {
            args,
            receipt: json!({
                "schema": "twarok.ssd_vram_preflight.v1",
                "memory_profile": self.name(),
                "backend_flags_verified": true,
                "gpu_device_enumerated": true,
                "gpu_reported_free_mib": free,
                "gpu_required_free_mib": gpu_minimum,
                "gpu_max_weight_budget_mib": free.saturating_sub(VRAM_RESERVE_MIB),
                "model_larger_than_gpu_weight_budget": model_mib > free.saturating_sub(VRAM_RESERVE_MIB),
                "native_auto_fit_requested": self.native_auto_fit(),
                "native_gpu_layer_count_unset": self.native_auto_fit(),
                "native_moe_cache_requested": self.native_moe_cache(),
                "native_moe_cache_budget_mib": moe_cache_mib,
                "moe_expert_count": moe_experts,
                "moe_experts_per_token": moe_active,
                "physical_available_mib_before_launch": pressure["physical_available_mib"],
                "commit_headroom_mib_before_launch": pressure["commit_headroom_mib"],
                "ram_reserve_mib": RAM_RESERVE_MIB,
                "minimum_available_ram_mib": RAM_RESERVE_MIB.saturating_add(model_mib.min(MAX_STAGING_MIB)),
                "commit_reserve_mib": COMMIT_RESERVE_MIB,
                "model_bytes": model_bytes,
                "model_location_attested_ssd": false,
                "gpu_allocations_attested": false,
                "note": "Mmap permits file-backed weight pages, not GPU-like SSD speed. Tiered modes leave GPU layer count unset and request native --fit. MoE-cache mode additionally keeps expert weights in host-backed storage and requests an existing native SLRU GPU cache sized conservatively from available VRAM. The native engine controls allocation, replacement and GPU/CPU execution; the selected model may still OOM or page heavily. Cache hit rate, SSD storage type, GPU allocations, performance and inference correctness are NOT attested by this preflight. No live model or other process is changed."
            }),
        })
    }

    fn validate_pressure(reading: &Value, model_mib: u64) -> Result<()> {
        Self::validate_pressure_for_profile(reading, model_mib, Self::Standard)
    }

    fn validate_pressure_for_profile(reading: &Value, model_mib: u64, profile: Self) -> Result<()> {
        let available = reading["physical_available_mib"]
            .as_u64()
            .context("available RAM measurement unavailable")?;
        ensure!(
            available >= RAM_RESERVE_MIB.saturating_add(model_mib.min(MAX_STAGING_MIB)),
            "owned model launch refused: insufficient physical RAM for 4 GiB reserve plus bounded model staging"
        );
        match reading["os"].as_str() {
            Some("windows") => {
                let headroom = reading["commit_headroom_mib"]
                    .as_u64()
                    .context("Windows commit headroom measurement unavailable")?;
                ensure!(
                    headroom
                        >= (if profile.native_auto_fit() {
                            model_mib.min(MAX_STAGING_MIB)
                        } else {
                            model_mib
                        })
                        .saturating_add(COMMIT_RESERVE_MIB),
                    "owned model launch refused: insufficient Windows commit headroom"
                );
            }
            Some("linux") => {
                // Linux allows overcommit; Committed_AS is not an allocation budget.
                let psi = reading["linux_memory_psi"]["full_avg10_percent"].as_f64();
                ensure!(
                    !psi.is_some_and(|pressure| pressure >= 1.0),
                    "owned model launch refused: active Linux memory pressure"
                );
            }
            _ => bail!("SSD-VRAM profile supports only Windows/Linux memory readings"),
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct ProfileLaunch {
    pub args: Vec<OsString>,
    pub receipt: Value,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_cache_budget_reserves_gpu_and_caps_size() {
        assert_eq!(MemoryProfile::moe_cache_budget_mib(6_144), None);
        assert_eq!(MemoryProfile::moe_cache_budget_mib(7_167), None);
        assert_eq!(MemoryProfile::moe_cache_budget_mib(7_168), Some(256));
        assert_eq!(MemoryProfile::moe_cache_budget_mib(10_240), Some(1024));
        assert_eq!(MemoryProfile::moe_cache_budget_mib(23_613), Some(2048));
        assert_eq!(MemoryProfile::moe_cache_budget_mib(100_000), Some(2048));
        assert!(MemoryProfile::SsdVramMoeCache.native_auto_fit());
        assert!(MemoryProfile::SsdVramMoeCache.native_moe_cache());
        assert!(MemoryProfile::SsdVramMoeCache
            .flags()
            .contains(&("--cpu-moe", None, "cpu_moe")));
        assert!(!MemoryProfile::SsdVramTiered.native_moe_cache());
        let args = MemoryProfile::SsdVramMoeCache.launch_args(Some(1024));
        assert!(args
            .windows(2)
            .any(|pair| { pair[0] == "--moe-cache-mib" && pair[1] == "1024" }));
        assert!(args.iter().any(|arg| arg == "--cpu-moe"));
        assert!(args
            .windows(2)
            .any(|pair| { pair[0] == "--fit" && pair[1] == "on" }));
        assert!(!MemoryProfile::SsdVramTiered
            .launch_args(Some(1024))
            .iter()
            .any(|arg| arg == "--moe-cache-mib"));
    }

    #[test]
    fn sparse_gguf_metadata_is_mandatory() {
        let mut evidence = supported();
        assert_eq!(MemoryProfile::moe_metadata(&evidence).unwrap(), (256, 8));
        evidence["model"]["metadata"] = json!({"general.architecture":"llama"});
        assert!(MemoryProfile::moe_metadata(&evidence).is_err());
        evidence = supported();
        evidence["model"]["metadata"]["qwen3moe.expert_used_count"] = json!(256);
        assert!(MemoryProfile::moe_metadata(&evidence).is_err());
    }

    #[tokio::test]
    async fn moe_cache_fails_closed_on_capabilities_layers_and_vram() {
        let mut evidence = supported();
        evidence["gpu_layers"] = json!(0);
        evidence["backend"]["capabilities"]["moe_cache_mib"] = json!(false);
        assert!(MemoryProfile::SsdVramMoeCache
            .prepare(&evidence, 12_000 * MIB)
            .await
            .unwrap_err()
            .to_string()
            .contains("--moe-cache-mib"));
        evidence["backend"]["capabilities"]["moe_cache_mib"] = json!(true);
        evidence["backend"]["capabilities"]["cpu_moe"] = json!(false);
        assert!(MemoryProfile::SsdVramMoeCache
            .prepare(&evidence, 12_000 * MIB)
            .await
            .unwrap_err()
            .to_string()
            .contains("--cpu-moe"));
        evidence["backend"]["capabilities"]["cpu_moe"] = json!(true);
        evidence["gpu_layers"] = json!(99);
        assert!(MemoryProfile::SsdVramMoeCache
            .prepare(&evidence, 12_000 * MIB)
            .await
            .is_err());
        evidence["gpu_layers"] = json!(0);
        evidence["backend"]["devices"][0]["free_mb"] = json!(7_167);
        assert!(MemoryProfile::SsdVramMoeCache
            .prepare(&evidence, 12_000 * MIB)
            .await
            .unwrap_err()
            .to_string()
            .contains("insufficient spare VRAM"));
    }

    #[test]
    fn tiered_mode_requires_native_fit_and_never_forces_host_bypass() {
        let profile = MemoryProfile::SsdVramTiered;
        assert!(profile.active());
        assert!(profile.native_auto_fit());
        assert!(profile
            .flags()
            .contains(&("--fit", Some("on"), "native_fit")));
        assert!(profile
            .flags()
            .contains(&("--fit-target", Some("1024"), "native_fit")));
        assert!(!profile
            .flags()
            .iter()
            .any(|(flag, _, _)| *flag == "--no-host"));
        assert!(!MemoryProfile::SsdVram.native_auto_fit());
        assert!(!MemoryProfile::SsdVramNoHost.native_auto_fit());
    }

    #[test]
    fn tiered_uses_bounded_commit_headroom_but_refuses_host_memory_pressure() {
        let ten_gib_available = json!({
            "os":"windows",
            "physical_available_mib":10000,
            "commit_headroom_mib":7168
        });
        let huge_file_mib = 90 * 1024;
        assert!(MemoryProfile::validate_pressure_for_profile(
            &ten_gib_available,
            huge_file_mib,
            MemoryProfile::SsdVramTiered
        )
        .is_ok());
        assert!(MemoryProfile::validate_pressure(&ten_gib_available, huge_file_mib).is_err());
        assert!(MemoryProfile::validate_pressure_for_profile(
            &json!({"os":"windows","physical_available_mib":10000,"commit_headroom_mib":7167}),
            huge_file_mib,
            MemoryProfile::SsdVramTiered
        )
        .is_err());
        assert!(MemoryProfile::validate_pressure_for_profile(
            &json!({"os":"windows","physical_available_mib":7900,"commit_headroom_mib":20000}),
            huge_file_mib,
            MemoryProfile::SsdVramTiered
        )
        .is_err());
    }

    #[tokio::test]
    async fn tiered_fails_closed_on_missing_native_fit_or_explicit_gpu_layers() {
        let mut report = supported();
        report["gpu_layers"] = json!(0);
        report["backend"]["capabilities"]["native_fit"] = json!(false);
        let err = MemoryProfile::SsdVramTiered
            .prepare(&report, 90 * 1024 * MIB)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("--fit"));
        report["backend"]["capabilities"]["native_fit"] = json!(true);
        report["gpu_layers"] = json!(99);
        let err = MemoryProfile::SsdVramTiered
            .prepare(&report, 90 * 1024 * MIB)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("--gpu-layers 0"));
    }

    fn supported() -> Value {
        json!({
            "gpu_layers":99,
            "selected_device":"Vulkan2",
            "model":{"metadata":{
                "general.architecture":"qwen3moe",
                "qwen3moe.expert_count":256,
                "qwen3moe.expert_used_count":8
            }},
            "backend":{
                "capabilities":{
                    "load_mode":true, "lazy_mode":true, "cache_ram":true,
                    "cache_type_k":true, "cache_type_v":true, "flash_attn":true,
                    "kv_offload":true,"parallel":true,"no_host":true,"native_fit":true,
                    "cpu_moe":true,"moe_cache_mib":true
                },
                "devices":[{"id":"Vulkan2","free_mb":16384}]
            }
        })
    }

    #[test]
    fn standard_profile_never_adds_any_flags() {
        assert!(MemoryProfile::Standard.flags().is_empty());
        assert!(!MemoryProfile::Standard.active());
    }

    #[test]
    fn opt_in_profile_uses_mmap_gpu_kv_and_one_slot_without_host_bypass() {
        let flags = MemoryProfile::SsdVram.flags();
        assert!(flags.contains(&("--load-mode", Some("mmap"), "load_mode")));
        assert!(flags.contains(&("--cache-type-k", Some("q8_0"), "cache_type_k")));
        assert!(flags.contains(&("--cache-type-v", Some("q8_0"), "cache_type_v")));
        assert!(flags.contains(&("--flash-attn", Some("on"), "flash_attn")));
        assert!(flags.contains(&("--cache-ram", Some("0"), "cache_ram")));
        assert!(!flags.iter().any(|(flag, _, _)| *flag == "--no-host"));
        assert!(MemoryProfile::SsdVramNoHost
            .flags()
            .iter()
            .any(|(flag, _, _)| *flag == "--no-host"));
    }

    #[test]
    fn pressure_is_not_confused_with_ram_and_linux_overcommit() {
        let windows =
            json!({"os":"windows","physical_available_mib":8000,"commit_headroom_mib":7800});
        assert!(MemoryProfile::validate_pressure(&windows, 3000).is_ok());
        // With 2.7 GiB weights, 6.3 GiB free RAM must not admit another owned
        // model, even when the GPU reports enough VRAM.
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":6300,"commit_headroom_mib":16000}),
            2700,
        )
        .is_err());
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":6800,"commit_headroom_mib":16000}),
            2700,
        )
        .is_ok());
        // Staging allowance is bounded for very large mmap'd weights.
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":7900,"commit_headroom_mib":40000}),
            12000,
        )
        .is_err());
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":8192,"commit_headroom_mib":40000}),
            12000,
        )
        .is_ok());
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":3000,"commit_headroom_mib":8000}),
            3000
        )
        .is_err());
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":8000,"commit_headroom_mib":3500}),
            3000
        )
        .is_err());
        let linux = json!({"os":"linux","physical_available_mib":8000,"commit_headroom_mib":0,"linux_memory_psi":{"full_avg10_percent":0.0}});
        assert!(MemoryProfile::validate_pressure(&linux, 3000).is_ok());
        assert!(MemoryProfile::validate_pressure(&json!({"os":"linux","physical_available_mib":8000,"linux_memory_psi":{"full_avg10_percent":2.0}}),3000).is_err());
    }

    #[tokio::test]
    async fn profile_fails_closed_before_spawning_on_insufficient_native_capability() {
        let mut evidence = supported();
        evidence["backend"]["capabilities"]["cache_ram"] = json!(false);
        assert!(MemoryProfile::SsdVram
            .prepare(&evidence, 1024 * MIB)
            .await
            .is_err());
        evidence = supported();
        evidence["gpu_layers"] = json!(0);
        assert!(MemoryProfile::SsdVram
            .prepare(&evidence, 1024 * MIB)
            .await
            .is_err());
        evidence = supported();
        evidence["backend"]["devices"][0]["free_mb"] = json!(200);
        assert!(MemoryProfile::SsdVram
            .prepare(&evidence, 1024 * MIB)
            .await
            .is_err());
        assert!(MemoryProfile::Standard
            .prepare(&Value::Null, 0)
            .await
            .is_ok());
    }
}
