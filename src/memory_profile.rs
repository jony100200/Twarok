//! Opt-in local SSD-mmap and GPU-memory launch profiles.
//! This module never schedules remote nodes, stages files or controls existing models.
use anyhow::{bail, ensure, Context, Result};
use clap::ValueEnum;
use serde_json::{json, Value};
use std::ffi::OsString;

const MIB: u64 = 1024 * 1024;
// Physical RAM kept free so the desktop stays responsive. Owner decision
// 2026-11-04: a small floor, not a budget; everything above it is for models.
// Commit headroom, below, is the rule that actually prevents a crash.
const RAM_RESERVE_MIB: u64 = 2048;
/// Environment override for the floor, in MiB (`TWAROK_RAM_FLOOR_MIB=0` lets the
/// owner give the whole machine to a model; unset or unparsable means the default).
pub const RAM_FLOOR_ENV: &str = "TWAROK_RAM_FLOOR_MIB";

/// The host RAM floor in effect: the owner's override when set, else 2 GiB.
pub fn ram_floor_mib() -> u64 {
    // Tests pin their fixtures to the default floor; an operator's override in
    // the environment must not change what they assert.
    if cfg!(test) {
        return RAM_RESERVE_MIB;
    }
    std::env::var(RAM_FLOOR_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(RAM_RESERVE_MIB)
}
/// Environment override for where experts live when they exceed physical RAM:
/// `arena` (the engine's Tier-2 RAM arena, `--moe-ram-mib`) or `page-cache` (the OS file cache).
pub const RAM_TIER_ENV: &str = "TWAROK_RAM_TIER";

/// Where experts that do not fit in RAM are kept between the card cache and the SSD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OversizeStore {
    /// The engine's own bounded RAM arena (`--moe-ram-mib`).
    Arena,
    /// The operating system's file cache over the memory-mapped model.
    PageCache,
}

impl OversizeStore {
    /// Linux defaults to the file cache: on a 46 GiB box with a 16 GB card the same 40 questions
    /// on a 71 GB model ran at 2.38 tok/s (13 s to first token) with it and 1.56 tok/s (25 s) with
    /// a 20 GB arena, and a 94 GB model showed the same order. Other systems keep the arena, where
    /// it was developed and measured.
    pub fn choose(value: Option<&str>, linux: bool) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("arena") => Self::Arena,
            Some("page-cache" | "pagecache" | "page_cache") => Self::PageCache,
            _ if linux => Self::PageCache,
            _ => Self::Arena,
        }
    }

    /// The store in effect for this process.
    pub fn current() -> Self {
        // Tests pin their fixtures to the arena plan; the environment must not change them.
        if cfg!(test) {
            return Self::Arena;
        }
        Self::choose(std::env::var(RAM_TIER_ENV).ok().as_deref(), cfg!(target_os = "linux"))
    }

    /// Engine arguments for a model whose experts exceed RAM, given the bounded arena budget.
    pub fn args(self, ram_mib: u64) -> Vec<OsString> {
        match self {
            Self::Arena => vec![OsString::from("--moe-ram-mib"), OsString::from(ram_mib.to_string())],
            Self::PageCache => Vec::new(),
        }
    }

    pub fn describe(self, ram_mib: u64) -> String {
        match self {
            Self::Arena => format!("Tier-2 RAM arena {ram_mib} MiB (--moe-ram-mib) + parallel pread"),
            Self::PageCache => format!(
                "OS file cache over the mapped model, no RAM arena (measured faster on Linux; {RAM_TIER_ENV}=arena restores the {ram_mib} MiB arena)"
            ),
        }
    }
}

// Smallest host working-set cap an operator may put on the engine: the floor
// plus room for the engine's own code, buffers and the pages it needs to make
// progress. Owner rule 2026-11-09: on the desktop host RAM is the scarce
// resource, VRAM and the NVMe are spent first; the cap is how that is enforced.
const HOST_RAM_CAP_MIN_ABOVE_FLOOR_MIB: u64 = 1024;

/// Validate an operator's host working-set cap for the engine process.
pub fn host_ram_cap_mib(requested: u64) -> Result<u64> {
    let minimum = ram_floor_mib().saturating_add(HOST_RAM_CAP_MIN_ABOVE_FLOOR_MIB);
    ensure!(
        requested >= minimum,
        "host RAM cap {requested} MiB is below the floor plus 1 GiB ({minimum} MiB)"
    );
    Ok(requested)
}

// Page-cache staging allowed for an mmap load on top of the floor. Direct-I/O
// profiles stream the file to the GPU and need none (all-GPU 35B-A3B: 990 MiB
// working set measured on the B60).
const MAX_STAGING_MIB: u64 = 2048;
const COMMIT_RESERVE_MIB: u64 = 3072;
const VRAM_RESERVE_MIB: u64 = 1024;
const MIN_GPU_WORK_MIB: u64 = 512;
// Keep room for dense layers, KV, graph buffers and driver overhead before
// giving any of the *currently free* GPU memory to an optional expert cache.
const MOE_CACHE_GPU_FLOOR_MIB: u64 = 6144;
const MOE_CACHE_MIN_MIB: u64 = 256;
const MOE_CACHE_MAX_MIB: u64 = 2048;
// Hot-expert plan: GPU memory kept free beyond weights, KV and cache for compute
// buffers, the driver and allocator fragmentation (measured: a 35B-A3B at 8k
// context used ~450 MiB of compute buffers on Vulkan; 2 GiB leaves margin).
const HOT_GPU_RESERVE_MIB: u64 = 2048;
// A 4 GB card cannot give up 2 GiB: the laptop RTX 3050 (3,367 MiB free) was
// refused outright on 2026-11-04. Compute buffers measured ~450 MiB at 8k on
// the B60, so the reserve scales with the card: one twelfth of the free
// memory, never below 512 MiB, never above the 2 GiB measured on 24 GB.
const HOT_GPU_RESERVE_MIN_MIB: u64 = 512;

/// GPU memory the hot-expert plan keeps free beyond weights, cache and KV.
pub fn hot_gpu_reserve_mib(free_mib: u64) -> u64 {
    (free_mib / 12).clamp(HOT_GPU_RESERVE_MIN_MIB, HOT_GPU_RESERVE_MIB)
}
// Cache for CPU-resident experts as a share of their bytes. 80 % was the
// measured sweet spot on the B60 (3 GiB for 3.85 GiB of host experts).
const HOT_CACHE_FRACTION_PERCENT: u64 = 80;
const HOT_CACHE_MIN_MIB: u64 = 256;
const HOT_CACHE_STEP_MIB: u64 = 256;
// Fallback KV estimate when the GGUF lacks attention geometry.
const HOT_KV_FALLBACK_MIB: u64 = 2048;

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
    /// Sparse MoE on one GPU: Twarok plans the fewest expert layers that must
    /// live in host RAM from the GGUF tensor sizes and free VRAM, gives those
    /// layers a native GPU expert cache, and turns on flash attention, large
    /// batches and direct-I/O loading.
    GpuMoeHot,
}

/// What `gpu-moe-hot` decided for one model on one GPU. Pure arithmetic on
/// header-derived sizes; nothing here is attested by a native run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HotExpertPlan {
    /// Leading layers whose routed experts stay in host RAM (`--n-cpu-moe`).
    pub cpu_expert_layers: u64,
    /// Native GPU expert cache for those layers (`--moe-cache-mib`), 0 if none.
    pub cache_mib: u64,
    /// Weights left resident on the GPU.
    pub gpu_weight_mib: u64,
    /// Expert bytes per layer used by the plan.
    pub expert_layer_mib: u64,
    /// Actual bytes in the leading host-expert layers, rounded up to MiB.
    /// Unlike an average per-layer estimate, this is safe for uneven layers.
    pub host_expert_mib: u64,
    /// KV cache estimate for the requested context.
    pub kv_estimate_mib: u64,
    /// Everything reserved beyond weights and cache.
    pub reserve_mib: u64,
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

    /// Profiles that may hand the native engine a GPU expert cache; they share
    /// the owned-process memory watchdog and the cache-statistics capture.
    pub fn native_moe_cache(self) -> bool {
        matches!(self, Self::SsdVramMoeCache | Self::GpuMoeHot)
    }

    /// Twarok itself decides GPU residency (explicit layer count plus a plan),
    /// so the whole-model-in-VRAM gate does not apply.
    pub fn plans_gpu_placement(self) -> bool {
        self == Self::GpuMoeHot
    }

    /// Safe bounded Tier-2 RAM arena budget when host-resident experts exceed
    /// physical available RAM minus headroom (floor + 12 GiB for dense/OS/CUDA/page-cache).
    pub fn bounded_moe_ram_mib(available_mib: u64, host_expert_mib: u64) -> Option<u64> {
        let floor = ram_floor_mib();
        if available_mib >= floor.saturating_add(host_expert_mib) {
            return None;
        }
        let headroom = floor.saturating_add(12_288);
        let budget = available_mib.saturating_sub(headroom) / 1024 * 1024;
        (budget >= 4096).then(|| budget.min(28_672))
    }

    /// Fewest expert layers in host RAM such that the rest of the weights, a
    /// cache for those layers, the KV estimate and a fixed reserve fit `free_mib`.
    /// `None` when even every expert layer on the CPU does not fit.
    pub fn plan_hot_experts(
        weight_mib: u64,
        expert_mib: u64,
        expert_layers: u64,
        kv_estimate_mib: u64,
        free_mib: u64,
    ) -> Option<HotExpertPlan> {
        if expert_layers == 0 || expert_mib == 0 || weight_mib < expert_mib {
            return None;
        }
        let reserve_mib = kv_estimate_mib.saturating_add(hot_gpu_reserve_mib(free_mib));
        let budget = free_mib.checked_sub(reserve_mib)?;
        let expert_layer_mib = expert_mib.div_ceil(expert_layers);
        if weight_mib <= budget {
            return Some(HotExpertPlan {
                cpu_expert_layers: 0,
                cache_mib: 0,
                gpu_weight_mib: weight_mib,
                expert_layer_mib,
                host_expert_mib: 0,
                kv_estimate_mib,
                reserve_mib,
            });
        }
        // Speed tracks the expert bytes resident in VRAM (static layers + cache):
        // measured on the B60, 6 host layers + 1 GiB cache (17.3 GB resident) gave
        // 57 tok/s, 8 host layers + 3 GiB (18.5 GB resident) gave 67, and 3.5 GiB
        // was no better than 3 GiB (doc 18, TW-BIG-013b/c/d). So: use ALL spare
        // VRAM as cache, at the fewest host layers that fit. Beyond 80 % coverage a
        // cache buys nothing, so when spare VRAM exceeds that cap, move one more
        // layer back to static residency instead; if the cap always binds, keep the
        // plan with the largest cache.
        let mut fallback: Option<HotExpertPlan> = None;
        for cpu_expert_layers in 1..=expert_layers {
            let gpu_weight_mib = weight_mib.saturating_sub(expert_layer_mib * cpu_expert_layers);
            let Some(spare) = budget.checked_sub(gpu_weight_mib) else {
                continue;
            };
            if spare < HOT_CACHE_MIN_MIB {
                continue;
            }
            let host_expert_mib = expert_layer_mib * cpu_expert_layers;
            let wanted = host_expert_mib * HOT_CACHE_FRACTION_PERCENT / 100;
            let cache_mib = (wanted.min(spare) / HOT_CACHE_STEP_MIB * HOT_CACHE_STEP_MIB)
                .max(HOT_CACHE_MIN_MIB);
            let plan = HotExpertPlan {
                cpu_expert_layers,
                cache_mib,
                gpu_weight_mib,
                expert_layer_mib,
                host_expert_mib,
                kv_estimate_mib,
                reserve_mib,
            };
            // All spare VRAM goes to the cache and the cap does not bind: done.
            if spare <= wanted {
                return Some(plan);
            }
            if fallback.is_none_or(|best| plan.cache_mib > best.cache_mib) {
                fallback = Some(plan);
            }
        }
        fallback
    }

    /// Environment override for the hot-plan layout: `cache-first` or `static`.
    pub const HOT_PLAN_ENV: &'static str = "TWAROK_HOT_PLAN";

    /// Whether to keep every expert layer in host RAM and spend all spare VRAM on the expert cache.
    ///
    /// Measured on an RTX 4060 Ti 16 GB (CUDA) with a 19.7 GB model, same 40 questions: the static
    /// plan (13 host layers, 512 MiB cache) gave 37.1 tok/s, all 40 layers in RAM with a 12 GB cache
    /// gave 61.7. A 71 GB model showed the same order. Other backends keep the static plan, which is
    /// what was measured on them and where one cache allocation can be limited to a few GiB.
    pub fn cache_first_layout(device: Option<&str>, override_value: Option<&str>) -> bool {
        match override_value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("cache-first" | "cache_first") => true,
            Some("static") => false,
            _ => device.is_some_and(|id| id.to_ascii_uppercase().starts_with("CUDA")),
        }
    }

    /// All expert layers in host RAM, the largest cache that fits (capped at the usual share of the
    /// experts). `None` when the dense weights, KV estimate and reserve leave no room for a cache.
    pub fn plan_hot_cache_first(
        weight_mib: u64,
        expert_mib: u64,
        expert_layers: u64,
        kv_estimate_mib: u64,
        free_mib: u64,
    ) -> Option<HotExpertPlan> {
        if expert_layers == 0 || expert_mib == 0 || weight_mib < expert_mib {
            return None;
        }
        let reserve_mib = kv_estimate_mib.saturating_add(hot_gpu_reserve_mib(free_mib));
        let budget = free_mib.checked_sub(reserve_mib)?;
        if weight_mib <= budget {
            return None; // the whole model fits; the static planner returns the no-offload plan
        }
        let gpu_weight_mib = weight_mib - expert_mib;
        let spare = budget.checked_sub(gpu_weight_mib)?;
        if spare < HOT_CACHE_MIN_MIB {
            return None;
        }
        let wanted = expert_mib * HOT_CACHE_FRACTION_PERCENT / 100;
        let cache_mib = (wanted.min(spare) / HOT_CACHE_STEP_MIB * HOT_CACHE_STEP_MIB).max(HOT_CACHE_MIN_MIB);
        Some(HotExpertPlan {
            cpu_expert_layers: expert_layers,
            cache_mib,
            gpu_weight_mib,
            expert_layer_mib: expert_mib.div_ceil(expert_layers),
            host_expert_mib: expert_mib,
            kv_estimate_mib,
            reserve_mib,
        })
    }

    /// The hot plan for a device: cache-first where it was measured faster, else the static plan.
    pub fn plan_hot_for_device(
        tensors: &Value,
        kv_estimate_mib: u64,
        free_mib: u64,
        device: Option<&str>,
    ) -> Option<HotExpertPlan> {
        let override_value = if cfg!(test) { None } else { std::env::var(Self::HOT_PLAN_ENV).ok() };
        if Self::cache_first_layout(device, override_value.as_deref()) {
            let plan = Self::plan_hot_cache_first(
                tensors["weight_bytes"].as_u64()?.div_ceil(MIB),
                tensors["expert_bytes"].as_u64()?.div_ceil(MIB),
                tensors["expert_layers"].as_u64()?,
                kv_estimate_mib,
                free_mib,
            );
            if plan.is_some() {
                return plan;
            }
        }
        Self::plan_hot_from_tensors(tensors, kv_estimate_mib, free_mib)
    }

    /// Plan native --n-cpu-moe using the exact leading expert-layer byte totals
    /// from GGUF headers. The native flag moves a prefix, not arbitrary experts.
    /// Older receipts without per-layer sizes retain the legacy uniform plan.
    pub fn plan_hot_from_tensors(
        tensors: &Value,
        kv_estimate_mib: u64,
        free_mib: u64,
    ) -> Option<HotExpertPlan> {
        let weight_bytes = tensors["weight_bytes"].as_u64()?;
        let expert_bytes = tensors["expert_bytes"].as_u64()?;
        let n_layers = tensors["expert_layers"].as_u64()?;
        let layer_bytes = match tensors.get("expert_bytes_by_layer") {
            None | Some(Value::Null) => {
                return Self::plan_hot_experts(
                    weight_bytes.div_ceil(MIB),
                    expert_bytes.div_ceil(MIB),
                    n_layers,
                    kv_estimate_mib,
                    free_mib,
                );
            }
            Some(Value::Object(map)) => map,
            _ => return None,
        };
        let count = usize::try_from(n_layers).ok()?;
        if count == 0 || layer_bytes.len() != count || expert_bytes > weight_bytes {
            return None;
        }
        let mut sizes = Vec::with_capacity(count);
        let mut sum = 0u64;
        for i in 0..count {
            let bytes = layer_bytes.get(&i.to_string())?.as_u64()?;
            if bytes == 0 {
                return None;
            }
            sum = sum.checked_add(bytes)?;
            sizes.push(bytes);
        }
        if sum != expert_bytes {
            return None;
        }
        let reserve_mib = kv_estimate_mib.saturating_add(hot_gpu_reserve_mib(free_mib));
        let budget = free_mib.checked_sub(reserve_mib)?;
        let layer_average_mib = expert_bytes.div_ceil(n_layers).div_ceil(MIB);
        let weight_mib = weight_bytes.div_ceil(MIB);
        if weight_mib <= budget {
            return Some(HotExpertPlan {
                cpu_expert_layers: 0,
                cache_mib: 0,
                gpu_weight_mib: weight_mib,
                expert_layer_mib: layer_average_mib,
                host_expert_mib: 0,
                kv_estimate_mib,
                reserve_mib,
            });
        }
        let mut prefix_bytes = 0u64;
        let mut fallback = None;
        for (index, bytes) in sizes.into_iter().enumerate() {
            prefix_bytes = prefix_bytes.checked_add(bytes)?;
            let gpu_weight_mib = weight_bytes.checked_sub(prefix_bytes)?.div_ceil(MIB);
            let Some(spare) = budget.checked_sub(gpu_weight_mib) else {
                continue;
            };
            if spare < HOT_CACHE_MIN_MIB {
                continue;
            }
            let host_expert_mib = prefix_bytes.div_ceil(MIB);
            let wanted = host_expert_mib.saturating_mul(HOT_CACHE_FRACTION_PERCENT) / 100;
            let cache_mib = wanted.min(spare) / HOT_CACHE_STEP_MIB * HOT_CACHE_STEP_MIB;
            if cache_mib < HOT_CACHE_MIN_MIB {
                continue;
            }
            let plan = HotExpertPlan {
                cpu_expert_layers: (index + 1) as u64,
                cache_mib,
                gpu_weight_mib,
                expert_layer_mib: layer_average_mib,
                host_expert_mib,
                kv_estimate_mib,
                reserve_mib,
            };
            if spare <= wanted {
                return Some(plan);
            }
            if fallback.is_none_or(|best: HotExpertPlan| plan.cache_mib > best.cache_mib) {
                fallback = Some(plan);
            }
        }
        fallback
    }

    /// f16 KV bytes for `context` tokens from the GGUF attention geometry:
    /// layers × tokens × kv_heads × (key + value length) × 2 bytes.
    /// Hybrid/sliding-window models need less; this over-estimates on purpose.
    pub fn kv_estimate_mib(metadata: &Value, context: u64) -> (u64, &'static str) {
        let meta = metadata.as_object();
        let count = |suffix: &str| {
            meta.and_then(|m| {
                m.iter()
                    .find(|(key, _)| key.ends_with(suffix))
                    .and_then(|(_, value)| value.as_u64())
            })
        };
        let (Some(layers), Some(kv_heads)) =
            (count(".block_count"), count(".attention.head_count_kv"))
        else {
            return (HOT_KV_FALLBACK_MIB, "fallback");
        };
        let head_dim = || {
            let embed = count(".embedding_length")?;
            let heads = count(".attention.head_count")?;
            (heads > 0).then(|| embed / heads)
        };
        let key = count(".attention.key_length").or_else(head_dim);
        let value = count(".attention.value_length").or_else(head_dim);
        let (Some(key), Some(value)) = (key, value) else {
            return (HOT_KV_FALLBACK_MIB, "fallback");
        };
        let bytes = layers
            .saturating_mul(context)
            .saturating_mul(kv_heads)
            .saturating_mul(key.saturating_add(value))
            .saturating_mul(2);
        (bytes.div_ceil(MIB), "gguf_attention_geometry")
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
            Self::GpuMoeHot => "gpu-moe-hot",
        }
    }

    pub fn active(self) -> bool {
        self != Self::Standard
    }

    fn flags(self) -> Vec<(&'static str, Option<&'static str>, &'static str)> {
        if !self.active() {
            return Vec::new();
        }
        if self == Self::GpuMoeHot {
            // Measured on the B60 with a 35B-A3B: flash attention plus 2048-token
            // batches doubled prompt speed; direct I/O avoids page-cache thrash.
            return vec![
                ("--flash-attn", Some("on"), "flash_attn"),
                ("--batch-size", Some("2048"), "batch_size"),
                ("--ubatch-size", Some("2048"), "ubatch_size"),
                ("--load-mode", Some("dio"), "load_mode"),
            ];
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
        self.launch_args_with_plan(moe_cache_mib, None)
    }

    fn launch_args_with_plan(
        self,
        moe_cache_mib: Option<u64>,
        plan: Option<HotExpertPlan>,
    ) -> Vec<OsString> {
        let mut args: Vec<OsString> = self
            .flags()
            .into_iter()
            .flat_map(|(flag, value, _)| {
                std::iter::once(OsString::from(flag)).chain(value.map(OsString::from))
            })
            .collect();
        if let Some(plan) = plan.filter(|plan| plan.cpu_expert_layers > 0) {
            args.extend([
                OsString::from("--n-cpu-moe"),
                OsString::from(plan.cpu_expert_layers.to_string()),
                OsString::from("--moe-cache-mib"),
                OsString::from(plan.cache_mib.to_string()),
            ]);
            return args;
        }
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
                env: Vec::new(),
                receipt: Value::Null,
            });
        }
        for (flag, _, capability) in self.flags() {
            ensure!(
                evidence["backend"]["capabilities"][capability] == true,
                "selected native backend does not advertise required profile flag {flag}"
            );
        }
        if self == Self::GpuMoeHot {
            return self.prepare_hot(evidence, model_bytes);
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
        let mut args = self.launch_args(moe_cache_mib);
        if self.native_moe_cache() && evidence["backend"]["capabilities"]["moe_ram_mib"] == true {
            if let Some(available) = pressure["physical_available_mib"].as_u64() {
                if let Some(ram_mib) = Self::bounded_moe_ram_mib(available, model_mib) {
                    args.extend(OversizeStore::current().args(ram_mib));
                }
            }
        }
        Ok(ProfileLaunch {
            args,
            env: Vec::new(),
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
                "ram_reserve_mib": ram_floor_mib(),
                "minimum_available_ram_mib": Self::physical_floor_mib(self, model_mib),
                "commit_reserve_mib": COMMIT_RESERVE_MIB,
                "model_bytes": model_bytes,
                "model_location_attested_ssd": false,
                "gpu_allocations_attested": false,
                "note": "Mmap permits file-backed weight pages, not GPU-like SSD speed. Tiered modes leave GPU layer count unset and request native --fit. MoE-cache mode additionally keeps expert weights in host-backed storage and requests an existing native SLRU GPU cache sized conservatively from available VRAM. The native engine controls allocation, replacement and GPU/CPU execution; the selected model may still OOM or page heavily. Cache hit rate, SSD storage type, GPU allocations, performance and inference correctness are NOT attested by this preflight. No live model or other process is changed."
            }),
        })
    }

    /// `gpu-moe-hot`: explicit positive GPU layers, a sparse GGUF with complete
    /// tensor sizes, an enumerated GPU with measured free VRAM, a plan that
    /// fits, and host RAM for the CPU-resident experts. Fails closed otherwise.
    fn prepare_hot(self, evidence: &Value, model_bytes: u64) -> Result<ProfileLaunch> {
        for capability in ["n_cpu_moe", "moe_cache_mib"] {
            ensure!(
                evidence["backend"]["capabilities"][capability] == true,
                "selected native backend does not advertise the hot-expert flag for {capability}"
            );
        }
        ensure!(
            evidence["gpu_layers"].as_u64().is_some_and(|n| n > 0),
            "gpu-moe-hot requires explicitly requested positive GPU layers (the plan moves experts, not layers)"
        );
        let (moe_experts, moe_active) = Self::moe_metadata(evidence)?;
        let tensors = &evidence["model"]["tensors"];
        ensure!(
            tensors["sizes_complete"] == true,
            "gpu-moe-hot requires complete GGUF tensor sizes (unknown tensor type in this file)"
        );
        let weight_mib = tensors["weight_bytes"]
            .as_u64()
            .context("GGUF weight bytes unavailable")?
            .div_ceil(MIB);
        let expert_mib = tensors["expert_bytes"]
            .as_u64()
            .context("GGUF expert bytes unavailable")?
            .div_ceil(MIB);
        let expert_layers = tensors["expert_layers"].as_u64().unwrap_or(0);
        ensure!(
            expert_layers > 0 && expert_mib > 0,
            "gpu-moe-hot requires routed-expert tensors (blk.N.ffn_*_exps) in the GGUF"
        );
        let context = evidence["context_size"]
            .as_u64()
            .context("gpu-moe-hot requires the requested context size")?;
        let (kv_estimate_mib, kv_source) =
            Self::kv_estimate_mib(&evidence["model"]["metadata"], context);
        let device = evidence["selected_device"]
            .as_str()
            .context("gpu-moe-hot requires an enumerated GPU device")?;
        let devices = evidence["backend"]["devices"]
            .as_array()
            .context("gpu-moe-hot requires native GPU inventory")?;
        let gpu = devices
            .iter()
            .find(|d| d["id"].as_str() == Some(device))
            .context("selected native GPU not present in the latest inventory")?;
        let free = gpu["free_mb"]
            .as_u64()
            .context("selected native GPU free VRAM cannot be measured")?;
        let plan = Self::plan_hot_for_device(tensors, kv_estimate_mib, free, Some(device))
            .with_context(|| format!(
                "gpu-moe-hot refused: even with all {expert_layers} expert layers in host RAM the dense weights, KV estimate and reserve exceed the {free} MiB free on {device}; use ssd-vram-moe-cache or a smaller quant"
            ))?;
        let host_expert_mib = plan.host_expert_mib;
        let model_mib = model_bytes.div_ceil(MIB);
        let pressure = crate::memory::observe(200)?;
        // The CPU-resident experts are computed from host RAM every token; the
        // rest of the file streams to the GPU with direct I/O. The commit
        // headroom rule still charges the whole file: a dio load commits
        // private pages for the weights it streams (29 GB observed for Ornith).
        Self::validate_pressure_for_profile(&pressure, model_mib, self)?;
        let available = pressure["physical_available_mib"]
            .as_u64()
            .context("available RAM measurement unavailable")?;
        let has_moe_ram = evidence["backend"]["capabilities"]["moe_ram_mib"] == true;
        let tier2_ram_mib = if has_moe_ram {
            Self::bounded_moe_ram_mib(available, host_expert_mib)
        } else {
            None
        };
        if tier2_ram_mib.is_none() {
            ensure!(
                available >= ram_floor_mib().saturating_add(host_expert_mib),
                "gpu-moe-hot refused: insufficient physical RAM for the planned host-resident experts plus the 2 GiB floor"
            );
        }
        let mut args = self.launch_args_with_plan(None, Some(plan));
        // Every expert layer in host RAM and the experts fit there: map the file instead of copying
        // it into private memory. Measured on Linux with the 19.7 GB model: a mapped load took 3 to
        // 7 s with the file cached, the direct-I/O load 58 to 140 s, at the same decode speed.
        if cfg!(target_os = "linux") && tier2_ram_mib.is_none() && plan.cpu_expert_layers == expert_layers {
            for idx in 0..args.len().saturating_sub(1) {
                if args[idx] == "--load-mode" {
                    args[idx + 1] = OsString::from("mmap");
                }
            }
        }
        // CUDA + every planned host expert fits in RAM: pin them and copy predicted next-layer experts early.
        let prefetch_env = moe_vram_prefetch_env(device, tier2_ram_mib.is_none(), host_expert_mib);
        if prefetch_env.is_some() {
            for idx in 0..args.len().saturating_sub(1) {
                if args[idx] == "--load-mode" {
                    args[idx + 1] = OsString::from("none");
                }
            }
        }
        let env = prefetch_env.clone().unwrap_or_default();
        if let Some(ram_mib) = tier2_ram_mib {
            // Tier-2 bounded RAM + Tier-3 parallel pread: keep virtual mmap instead of dio malloc,
            // cap ubatch-size to 512 to bound CUDA copy staging, and pass --moe-ram-mib.
            for idx in 0..args.len().saturating_sub(1) {
                if args[idx] == "--load-mode" {
                    args[idx + 1] = OsString::from("mmap");
                } else if args[idx] == "--ubatch-size" {
                    args[idx + 1] = OsString::from("512");
                }
            }
            args.extend(OversizeStore::current().args(ram_mib));
            args.extend([OsString::from("--cache-ram"), OsString::from("0")]);
        }
        Ok(ProfileLaunch {
            args,
            env,
            receipt: json!({
                "schema": "twarok.gpu_moe_hot_preflight.v1",
                "memory_profile": self.name(),
                "moe_vram_prefetch": prefetch_env.is_some(),
                "backend_flags_verified": true,
                "gpu_device_enumerated": true,
                "gpu_reported_free_mib": free,
                "model_bytes": model_bytes,
                "weight_mib_from_headers": weight_mib,
                "expert_mib_from_headers": expert_mib,
                "expert_layers": expert_layers,
                "expert_layer_mib": plan.expert_layer_mib,
                "expert_prefix_bytes_exact": tensors["expert_bytes_by_layer"].is_object(),
                "moe_expert_count": moe_experts,
                "moe_experts_per_token": moe_active,
                "context_size": context,
                "kv_estimate_mib": plan.kv_estimate_mib,
                "kv_estimate_source": kv_source,
                "gpu_reserve_mib": hot_gpu_reserve_mib(free),
                "planned_cpu_expert_layers": plan.cpu_expert_layers,
                "planned_host_expert_mib": host_expert_mib,
                "native_moe_cache_requested": plan.cache_mib > 0,
                "native_moe_cache_budget_mib": plan.cache_mib,
                "native_moe_ram_mib": tier2_ram_mib,
                "planned_gpu_weight_mib": plan.gpu_weight_mib,
                "planned_gpu_total_mib": plan.gpu_weight_mib + plan.cache_mib + plan.reserve_mib,
                "cache_fraction_percent": HOT_CACHE_FRACTION_PERCENT,
                "physical_available_mib_before_launch": available,
                "commit_headroom_mib_before_launch": pressure["commit_headroom_mib"],
                "gpu_allocations_attested": false,
                "note": "Plan = fewest leading expert layers in host RAM such that remaining weights + a GPU expert cache (80 % of host expert bytes, rounded to 256 MiB) + an f16 KV estimate + reserve fit free VRAM. When host experts exceed physical RAM and native --moe-ram-mib is supported, switches to bounded Tier-2 RAM + Tier-3 parallel pread with mmap. Current GGUF headers supply exact per-layer expert bytes; old receipts without them use an approximate uniform-layer plan. Native allocation, replacement, speed and correctness are not attested."
            }),
        })
    }

    fn validate_pressure(reading: &Value, model_mib: u64) -> Result<()> {
        Self::validate_pressure_for_profile(reading, model_mib, Self::Standard)
    }

    /// Physical RAM that must be available before an owned launch: the floor,
    /// plus a bounded page-cache allowance only when the profile maps the file.
    /// gpu-moe-hot streams with direct I/O; its host-resident experts are
    /// charged by the plan-aware rule, the same figure `doctor` reports.
    pub fn physical_floor_mib(profile: Self, model_mib: u64) -> u64 {
        let staging = if profile == Self::GpuMoeHot {
            0
        } else {
            model_mib.min(MAX_STAGING_MIB)
        };
        ram_floor_mib().saturating_add(staging)
    }

    fn validate_pressure_for_profile(reading: &Value, model_mib: u64, profile: Self) -> Result<()> {
        let available = reading["physical_available_mib"]
            .as_u64()
            .context("available RAM measurement unavailable")?;
        ensure!(
            available >= Self::physical_floor_mib(profile, model_mib),
            "owned model launch refused: available RAM is below the 2 GiB floor plus the mmap staging allowance"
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
                    !psi.is_some_and(|pressure| pressure >= 10.0
                        || (available < 16_384 && pressure >= 1.0)),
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
    /// Environment for the native process (empty unless a plan needs engine opt-ins).
    pub env: Vec<(OsString, OsString)>,
    pub receipt: Value,
}

/// Next-layer VRAM prefetch of the KS engine (LLAMA_MOE_VRAM_PREFETCH, engine 2f72f584a): the experts the next layer is
/// predicted to need are copied to the GPU expert cache on a second CUDA stream while the current layer runs. It needs the
/// host experts in pinned RAM (`--load-mode none`). Measured on an RTX 4060 Ti (PCIe 3.0 x8), Ornith 35B, exact output:
/// +17 % / +9 % / +3 % decode at a 2 / 5 / 10 GB expert cache; neutral for a 122B streamed from NVMe, so it stays off
/// when the experts do not fit in RAM. CUDA only (the copy path is CUDA streams/events); Vulkan and SYCL keep their plan.
/// `TWAROK_MOE_PREFETCH=0` turns it off.
pub fn moe_vram_prefetch_env(device: &str, experts_ram_resident: bool, host_expert_mib: u64) -> Option<Vec<(OsString, OsString)>> {
    let opted_out = std::env::var("TWAROK_MOE_PREFETCH").map(|v| v == "0").unwrap_or(false);
    if opted_out || !device.starts_with("CUDA") || !experts_ram_resident || host_expert_mib == 0 {
        return None;
    }
    let pinned_mib = host_expert_mib + host_expert_mib / 10 + 1024; // experts + 10 % + 1 GiB for the engine's own host buffers
    Some(vec![
        (OsString::from("LLAMA_MOE_VRAM_PREFETCH"), OsString::from("1")),
        (OsString::from("GGML_CUDA_MAX_PINNED_MB"), OsString::from(pinned_mib.to_string())),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_vram_prefetch_only_on_cuda_with_ram_resident_experts() {
        let env = moe_vram_prefetch_env("CUDA0", true, 16_000).expect("CUDA + RAM-resident experts");
        assert!(env.iter().any(|(k, v)| k == "LLAMA_MOE_VRAM_PREFETCH" && v == "1"));
        assert!(env.iter().any(|(k, v)| k == "GGML_CUDA_MAX_PINNED_MB" && v == "18624"));
        assert!(moe_vram_prefetch_env("CUDA0", false, 16_000).is_none(), "disk-streamed experts: off");
        assert!(moe_vram_prefetch_env("Vulkan0", true, 16_000).is_none(), "Vulkan: off");
        assert!(moe_vram_prefetch_env("SYCL0", true, 16_000).is_none(), "SYCL: off");
        assert!(moe_vram_prefetch_env("CUDA0", true, 0).is_none(), "no host experts: off");
    }

    #[test]
    fn host_ram_cap_refuses_below_floor_plus_one_gib() {
        let floor = ram_floor_mib();
        let error = host_ram_cap_mib(floor + 1023).unwrap_err().to_string();
        assert!(error.contains("host RAM cap"), "{error}");
        assert_eq!(host_ram_cap_mib(floor + 1024).unwrap(), floor + 1024);
        assert_eq!(host_ram_cap_mib(65_536).unwrap(), 65_536);
    }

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
    fn gpu_moe_hot_charges_reserve_only_for_physical_ram_like_doctor() {
        // 2026-11-04 on the B60 box: 7,289 MiB available, Ornith 20,708 MiB on
        // disk, plan = all weights on the GPU. doctor said "host RAM needed
        // 4096 MiB" and OK; run refused with the generic 4 GiB staging term.
        let box_state = json!({
            "os":"windows",
            "physical_available_mib":7289,
            "commit_headroom_mib":60823
        });
        let ornith_mib = 20708;
        assert!(MemoryProfile::validate_pressure_for_profile(
            &box_state,
            ornith_mib,
            MemoryProfile::GpuMoeHot
        )
        .is_ok());
        // A mapped profile still needs floor + staging (4 GiB); hot does not.
        let three_gib =
            json!({"os":"windows","physical_available_mib":3000,"commit_headroom_mib":60823});
        assert!(MemoryProfile::validate_pressure_for_profile(
            &three_gib,
            ornith_mib,
            MemoryProfile::SsdVramTiered
        )
        .is_err());
        assert!(MemoryProfile::validate_pressure_for_profile(
            &three_gib,
            ornith_mib,
            MemoryProfile::GpuMoeHot
        )
        .is_ok());
        // Below the 2 GiB floor itself the hot profile still refuses.
        assert!(MemoryProfile::validate_pressure_for_profile(
            &json!({"os":"windows","physical_available_mib":2047,"commit_headroom_mib":60823}),
            ornith_mib,
            MemoryProfile::GpuMoeHot
        )
        .is_err());
        // The commit rule still charges the whole file for a dio load.
        assert!(MemoryProfile::validate_pressure_for_profile(
            &json!({"os":"windows","physical_available_mib":7289,"commit_headroom_mib":23000}),
            ornith_mib,
            MemoryProfile::GpuMoeHot
        )
        .is_err());
    }

    #[test]
    fn tiered_uses_bounded_commit_headroom_but_refuses_host_memory_pressure() {
        let ten_gib_available = json!({
            "os":"windows",
            "physical_available_mib":10000,
            "commit_headroom_mib":5120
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
            &json!({"os":"windows","physical_available_mib":10000,"commit_headroom_mib":5119}),
            huge_file_mib,
            MemoryProfile::SsdVramTiered
        )
        .is_err());
        // mmap profile: 2 GiB floor + 2 GiB staging = 4 GiB of RAM must be free.
        assert!(MemoryProfile::validate_pressure_for_profile(
            &json!({"os":"windows","physical_available_mib":4095,"commit_headroom_mib":20000}),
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

    // Ornith-1.5-35B-A3B Q4_K_M header sizes (41 expert layers) on an Arc Pro B60.
    const ORNITH_WEIGHT_MIB: u64 = 20_697;
    const ORNITH_EXPERT_MIB: u64 = 19_098;
    const ORNITH_EXPERT_LAYERS: u64 = 41;

    #[test]
    fn hot_plan_fits_a_four_gb_card_with_a_scaled_reserve() {
        // Laptop RTX 3050, 3,367 MiB free, IQ2_S cut: ~2,300 MiB dense, ~10,400 MiB
        // experts over 41 layers, KV 164 MiB at 2k. The fixed 2 GiB reserve refused
        // this outright; the scaled reserve (512 MiB) leaves room for the dense part.
        assert_eq!(hot_gpu_reserve_mib(3_367), 512);
        let plan = MemoryProfile::plan_hot_experts(12_700, 10_400, 41, 164, 3_367).unwrap();
        assert_eq!(plan.reserve_mib, 164 + 512);
        assert!(plan.cpu_expert_layers >= 38 && plan.cpu_expert_layers <= 41);
        assert!(plan.gpu_weight_mib + plan.cache_mib + plan.reserve_mib <= 3_367);
        // Still refused when even the dense part does not fit.
        assert!(MemoryProfile::plan_hot_experts(12_700, 10_400, 41, 164, 2_600).is_none());
    }

    #[test]
    fn hot_plan_keeps_everything_on_the_gpu_when_it_fits() {
        let plan = MemoryProfile::plan_hot_experts(
            ORNITH_WEIGHT_MIB,
            ORNITH_EXPERT_MIB,
            ORNITH_EXPERT_LAYERS,
            688,
            23_894,
        )
        .unwrap();
        assert_eq!(plan.cpu_expert_layers, 0);
        assert_eq!(plan.cache_mib, 0);
        assert_eq!(plan.gpu_weight_mib, ORNITH_WEIGHT_MIB);
        assert_eq!(plan.reserve_mib, 688 + hot_gpu_reserve_mib(23_894));
        assert_eq!(hot_gpu_reserve_mib(23_894), 1991);
        assert_eq!(plan.expert_layer_mib, 466);
    }

    #[test]
    fn hot_plan_moves_the_fewest_expert_layers_and_caches_them() {
        // 4 GiB less free VRAM than the B60 reports: the plan must give up layers.
        let plan = MemoryProfile::plan_hot_experts(
            ORNITH_WEIGHT_MIB,
            ORNITH_EXPERT_MIB,
            ORNITH_EXPERT_LAYERS,
            688,
            19_894,
        )
        .unwrap();
        assert!(plan.cpu_expert_layers > 0 && plan.cpu_expert_layers < ORNITH_EXPERT_LAYERS);
        assert!(plan.cache_mib >= HOT_CACHE_MIN_MIB);
        assert_eq!(plan.cache_mib % HOT_CACHE_STEP_MIB, 0);
        assert!(plan.gpu_weight_mib + plan.cache_mib + plan.reserve_mib <= 19_894);
        // One fewer CPU layer would not have fitted with a minimum cache.
        let one_less = ORNITH_WEIGHT_MIB - plan.expert_layer_mib * (plan.cpu_expert_layers - 1);
        assert!(one_less + HOT_CACHE_MIN_MIB + plan.reserve_mib > 19_894);
        // The cache never exceeds 80 % of the host-resident expert bytes.
        assert!(plan.cache_mib <= plan.expert_layer_mib * plan.cpu_expert_layers * 80 / 100);
    }

    #[test]
    fn hot_plan_uses_spare_vram_for_a_large_cache_when_available() {
        // Dense weights are small, experts are big, lots of VRAM: cache capped at 80 %.
        let plan = MemoryProfile::plan_hot_experts(10_000, 9_000, 9, 100, 11_000).unwrap();
        assert_eq!(plan.expert_layer_mib, 1_000);
        assert!(plan.cpu_expert_layers >= 2);
        assert!(plan.cache_mib <= plan.cpu_expert_layers * 800);
        assert!(plan.gpu_weight_mib + plan.cache_mib + plan.reserve_mib <= 11_000);
    }

    #[test]
    fn exact_expert_prefix_prevents_inaccurate_vram_and_ram_budgets() {
        // An uneven three-layer MoE: average accounting would place 4,000 MiB
        // in host RAM at N=2, while the actual prefix contains 5,000 MiB.
        let tensors = json!({
            "weight_bytes": 10_000 * MIB,
            "expert_bytes": 6_000 * MIB,
            "expert_layers": 3,
            "expert_bytes_by_layer": {
                "0": 1_000 * MIB, "1": 4_000 * MIB, "2": 1_000 * MIB
            }
        });
        let exact = MemoryProfile::plan_hot_from_tensors(&tensors, 0, 8_000).unwrap();
        assert_eq!(exact.cpu_expert_layers, 2);
        assert_eq!(exact.host_expert_mib, 5_000);
        assert_eq!(exact.gpu_weight_mib, 5_000);
        assert_eq!(exact.cache_mib, 2_304);
        assert!(exact.gpu_weight_mib + exact.cache_mib + exact.reserve_mib <= 8_000);
        let estimated = MemoryProfile::plan_hot_experts(10_000, 6_000, 3, 0, 8_000).unwrap();
        assert_ne!(estimated.host_expert_mib, exact.host_expert_mib);
        // A legacy receipt has no map and retains the old behaviour.
        let mut old = tensors.clone();
        old.as_object_mut().unwrap().remove("expert_bytes_by_layer");
        assert_eq!(
            MemoryProfile::plan_hot_from_tensors(&old, 0, 8_000),
            Some(estimated)
        );
    }

    #[test]
    fn exact_expert_prefix_rejects_sparse_or_inconsistent_headers() {
        let mut tensors = json!({
            "weight_bytes": 10_000 * MIB, "expert_bytes": 6_000 * MIB,
            "expert_layers": 3,
            "expert_bytes_by_layer": {"0": 1_000 * MIB, "1": 4_000 * MIB, "2": 1_000 * MIB}
        });
        tensors["expert_bytes_by_layer"]
            .as_object_mut()
            .unwrap()
            .remove("1");
        assert!(MemoryProfile::plan_hot_from_tensors(&tensors, 0, 8_000).is_none());
        tensors["expert_bytes_by_layer"]["1"] = json!(3_000 * MIB);
        assert!(MemoryProfile::plan_hot_from_tensors(&tensors, 0, 8_000).is_none());
    }

    #[test]
    fn hot_plan_refuses_when_dense_weights_alone_do_not_fit() {
        assert!(MemoryProfile::plan_hot_experts(
            ORNITH_WEIGHT_MIB,
            ORNITH_EXPERT_MIB,
            ORNITH_EXPERT_LAYERS,
            688,
            2_000 // dense 1,599 MiB + KV 688 + 512 reserve > 2,000
        )
        .is_none());
        assert!(MemoryProfile::plan_hot_experts(100, 0, 0, 0, 100_000).is_none());
        assert!(MemoryProfile::plan_hot_experts(100, 200, 2, 0, 100_000).is_none());
    }

    #[test]
    fn kv_estimate_uses_gguf_geometry_and_falls_back_when_absent() {
        let meta = json!({
            "qwen35moe.block_count": 41,
            "qwen35moe.attention.head_count_kv": 2,
            "qwen35moe.attention.key_length": 256,
            "qwen35moe.attention.value_length": 256
        });
        // 41 layers × 8192 tokens × 2 kv heads × (256+256) × 2 bytes = 656 MiB
        assert_eq!(
            MemoryProfile::kv_estimate_mib(&meta, 8192),
            (656, "gguf_attention_geometry")
        );
        let derived = json!({
            "llama.block_count": 32,
            "llama.attention.head_count_kv": 8,
            "llama.attention.head_count": 32,
            "llama.embedding_length": 4096
        });
        // 32 layers × 4096 tokens × 8 heads × (128+128) × 2 bytes = 512 MiB
        assert_eq!(
            MemoryProfile::kv_estimate_mib(&derived, 4096),
            (512, "gguf_attention_geometry")
        );
        assert_eq!(
            MemoryProfile::kv_estimate_mib(&json!({"general.architecture":"x"}), 8192),
            (HOT_KV_FALLBACK_MIB, "fallback")
        );
    }

    #[test]
    fn hot_profile_flags_and_plan_arguments() {
        let flags = MemoryProfile::GpuMoeHot.flags();
        assert!(flags.contains(&("--flash-attn", Some("on"), "flash_attn")));
        assert!(flags.contains(&("--batch-size", Some("2048"), "batch_size")));
        assert!(flags.contains(&("--ubatch-size", Some("2048"), "ubatch_size")));
        assert!(flags.contains(&("--load-mode", Some("dio"), "load_mode")));
        assert!(!flags
            .iter()
            .any(|(flag, _, _)| *flag == "--fit" || *flag == "--cpu-moe"));
        assert!(MemoryProfile::GpuMoeHot.native_moe_cache());
        assert!(MemoryProfile::GpuMoeHot.plans_gpu_placement());
        assert!(!MemoryProfile::GpuMoeHot.native_auto_fit());
        let plan = HotExpertPlan {
            cpu_expert_layers: 8,
            cache_mib: 3072,
            gpu_weight_mib: 0,
            expert_layer_mib: 0,
            host_expert_mib: 0,
            kv_estimate_mib: 0,
            reserve_mib: 0,
        };
        let args = MemoryProfile::GpuMoeHot.launch_args_with_plan(None, Some(plan));
        assert!(args
            .windows(2)
            .any(|p| p[0] == "--n-cpu-moe" && p[1] == "8"));
        assert!(args
            .windows(2)
            .any(|p| p[0] == "--moe-cache-mib" && p[1] == "3072"));
        let resident = HotExpertPlan {
            cpu_expert_layers: 0,
            cache_mib: 0,
            ..plan
        };
        let args = MemoryProfile::GpuMoeHot.launch_args_with_plan(None, Some(resident));
        assert!(!args
            .iter()
            .any(|a| a == "--n-cpu-moe" || a == "--moe-cache-mib"));
    }

    #[tokio::test]
    async fn hot_profile_fails_closed_on_layers_sizes_and_capabilities() {
        let mut evidence = supported();
        evidence["backend"]["capabilities"]["n_cpu_moe"] = json!(true);
        evidence["backend"]["capabilities"]["batch_size"] = json!(true);
        evidence["backend"]["capabilities"]["ubatch_size"] = json!(true);
        evidence["context_size"] = json!(8192);
        evidence["model"]["tensors"] = json!({
            "weight_bytes": ORNITH_WEIGHT_MIB * MIB, "expert_bytes": ORNITH_EXPERT_MIB * MIB,
            "expert_layers": ORNITH_EXPERT_LAYERS, "sizes_complete": true
        });
        let mut no_layers = evidence.clone();
        no_layers["gpu_layers"] = json!(0);
        let err = MemoryProfile::GpuMoeHot
            .prepare(&no_layers, ORNITH_WEIGHT_MIB * MIB)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("positive GPU layers"));
        let mut unknown = evidence.clone();
        unknown["model"]["tensors"]["sizes_complete"] = json!(false);
        let err = MemoryProfile::GpuMoeHot
            .prepare(&unknown, ORNITH_WEIGHT_MIB * MIB)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("tensor sizes"));
        let mut no_flag = evidence.clone();
        no_flag["backend"]["capabilities"]["n_cpu_moe"] = json!(false);
        let err = MemoryProfile::GpuMoeHot
            .prepare(&no_flag, ORNITH_WEIGHT_MIB * MIB)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("n_cpu_moe"));
        let mut tiny_gpu = evidence.clone();
        tiny_gpu["backend"]["devices"][0]["free_mb"] = json!(4_000);
        let err = MemoryProfile::GpuMoeHot
            .prepare(&tiny_gpu, ORNITH_WEIGHT_MIB * MIB)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("gpu-moe-hot refused"));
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
        // With 2.7 GiB mapped weights the floor plus staging is 4 GiB: 3.9 GiB
        // free must not admit another owned model, 4.2 GiB may.
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":3900,"commit_headroom_mib":16000}),
            2700,
        )
        .is_err());
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":4200,"commit_headroom_mib":16000}),
            2700,
        )
        .is_ok());
        // Staging allowance is bounded (2 GiB) for very large mapped weights.
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":4095,"commit_headroom_mib":40000}),
            12000,
        )
        .is_err());
        assert!(MemoryProfile::validate_pressure(
            &json!({"os":"windows","physical_available_mib":4096,"commit_headroom_mib":40000}),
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

    #[test]
    fn oversize_store_defaults_to_the_file_cache_on_linux_and_honours_the_override() {
        assert_eq!(OversizeStore::choose(None, true), OversizeStore::PageCache);
        assert_eq!(OversizeStore::choose(None, false), OversizeStore::Arena);
        assert_eq!(OversizeStore::choose(Some("arena"), true), OversizeStore::Arena);
        assert_eq!(OversizeStore::choose(Some(" Page-Cache "), false), OversizeStore::PageCache);
        assert_eq!(OversizeStore::choose(Some("nonsense"), true), OversizeStore::PageCache);
        assert!(OversizeStore::PageCache.args(20_480).is_empty());
        assert_eq!(
            OversizeStore::Arena.args(20_480),
            vec![OsString::from("--moe-ram-mib"), OsString::from("20480")]
        );
    }

    #[test]
    fn cache_first_plan_keeps_all_layers_in_ram_and_fills_the_card_with_cache() {
        // 19.7 GB model shaped like the measured one: 18,750 MiB weights, 16,320 MiB experts in 40 layers.
        let plan = MemoryProfile::plan_hot_cache_first(18_750, 16_320, 40, 656, 15_610).unwrap();
        assert_eq!(plan.cpu_expert_layers, 40);
        assert_eq!(plan.host_expert_mib, 16_320);
        assert_eq!(plan.gpu_weight_mib, 2_430);
        // spare VRAM after dense weights, KV and reserve, rounded down to the cache step
        let spare = 15_610 - 656 - hot_gpu_reserve_mib(15_610) - 2_430;
        assert_eq!(plan.cache_mib, spare.min(16_320 * 80 / 100) / 256 * 256);
        assert!(plan.cache_mib >= 8_192);
        // a model that fits whole needs no offload plan from this path
        assert!(MemoryProfile::plan_hot_cache_first(10_000, 9_000, 9, 100, 16_000).is_none());
        // dense part alone does not fit: no plan
        assert!(MemoryProfile::plan_hot_cache_first(30_000, 10_000, 10, 100, 16_000).is_none());
    }

    #[test]
    fn cache_first_layout_is_chosen_for_cuda_and_can_be_overridden() {
        assert!(MemoryProfile::cache_first_layout(Some("CUDA0"), None));
        assert!(!MemoryProfile::cache_first_layout(Some("SYCL0"), None));
        assert!(!MemoryProfile::cache_first_layout(Some("Vulkan0"), None));
        assert!(!MemoryProfile::cache_first_layout(None, None));
        assert!(MemoryProfile::cache_first_layout(Some("SYCL0"), Some("cache-first")));
        assert!(!MemoryProfile::cache_first_layout(Some("CUDA0"), Some("static")));
    }

    #[test]
    fn bounded_moe_ram_caps_oversized_host_experts_safely() {
        assert_eq!(MemoryProfile::bounded_moe_ram_mib(44_000, 20_000), None);
        assert_eq!(
            MemoryProfile::bounded_moe_ram_mib(44_000, 65_000),
            Some(28_672)
        );
        assert_eq!(
            MemoryProfile::bounded_moe_ram_mib(64_000, 80_000),
            Some(28_672)
        );
        assert_eq!(MemoryProfile::bounded_moe_ram_mib(14_000, 65_000), None);
    }
}
