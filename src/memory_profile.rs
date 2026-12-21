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
        // The bundled Windows native backend falls back to host mmap even
        // when --moe-ram-mib is accepted. Do not plan an unavailable arena.
        if cfg!(windows) {
            return Self::PageCache;
        }
        Self::choose(
            std::env::var(RAM_TIER_ENV).ok().as_deref(),
            cfg!(target_os = "linux"),
        )
    }

    /// Engine arguments for a model whose experts exceed RAM, given the bounded arena budget.
    pub fn args(self, ram_mib: u64) -> Vec<OsString> {
        match self {
            Self::Arena => vec![
                OsString::from("--moe-ram-mib"),
                OsString::from(ram_mib.to_string()),
            ],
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
    /// Native transformer-layer prefix length (not the count of MoE layers).
    /// Routed experts in the first N transformer layers stay in host RAM.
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
        match override_value
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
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
        let cache_mib =
            (wanted.min(spare) / HOT_CACHE_STEP_MIB * HOT_CACHE_STEP_MIB).max(HOT_CACHE_MIN_MIB);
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

    /// Qwen4's native loader marks the large per-layer token table TENSOR_READ_LAZY.
    /// Report the potential saving separately from the conservative launch gate.
    /// No other architecture or incomplete tensor catalog is assumed eligible.
    pub fn qwen4_ple_budget(model: &Value, capabilities: &Value) -> Option<Value> {
        if model["metadata"]["general.architecture"].as_str() != Some("qwen4exp")
            || capabilities["lazy_mode"] != true
            || capabilities["load_mode"] != true
        {
            return None;
        }
        let t = &model["tensors"];
        if t["sizes_complete"] != true {
            return None;
        }
        let total = t["weight_bytes"].as_u64()?;
        let ple = t["layer_embedding_bytes"].as_u64()?;
        let experts = t["expert_bytes"].as_u64()?;
        // Native AUTO lazy threshold is strictly greater than 4 GiB.
        if ple <= 4 * 1024 * MIB {
            return None;
        }
        let main = total.checked_sub(ple)?;
        let dense = main.checked_sub(experts)?;
        Some(json!({
            "schema": "twarok.ple_budget.v1",
            "total_weight_bytes": total,
            "layer_embedding_bytes": ple,
            "main_weight_bytes": main,
            "routed_expert_bytes": experts,
            "non_expert_main_bytes": dense,
            "required_load_mode": "mmap",
            "required_lazy_mode": "auto",
            "placement_attested": false,
            "note": "Potential file-backed PLE placement; not deducted from the existing conservative launch admission until native device allocation is qualified."
        }))
    }

    /// Compute a conditional hot-cache plan for Qwen4 without charging the
    /// file-backed PLE table against GPU weights. This is an estimate only:
    /// callers must not use it for admission before placement qualification.
    pub fn qwen4_ple_hot_candidate(
        model: &Value,
        capabilities: &Value,
        kv_mib: u64,
        free_mib: u64,
        device: Option<&str>,
    ) -> Option<Value> {
        let budget = Self::qwen4_ple_budget(model, capabilities)?;
        if capabilities["n_cpu_moe"] != true || capabilities["moe_cache_mib"] != true {
            return None;
        }
        let mut tensors = model["tensors"].clone();
        // The actual per-layer byte map is required, not the legacy uniform estimate.
        if !tensors["expert_bytes_by_layer"].is_object() {
            return None;
        }
        tensors["weight_bytes"] = budget["main_weight_bytes"].clone();
        let plan = Self::plan_hot_for_device(&tensors, kv_mib, free_mib, device)?;
        Some(json!({
            "schema": "twarok.qwen4_ple_hot_candidate.v1",
            "cpu_expert_layers": plan.cpu_expert_layers,
            "host_expert_mib": plan.host_expert_mib,
            "gpu_weight_mib": plan.gpu_weight_mib,
            "gpu_expert_cache_mib": plan.cache_mib,
            "kv_estimate_mib": plan.kv_estimate_mib,
            "reserve_mib": plan.reserve_mib,
            "gpu_total_mib": plan.gpu_weight_mib.checked_add(plan.cache_mib)?.checked_add(plan.reserve_mib)?,
            "ple_bytes": budget["layer_embedding_bytes"],
            "launch_admitted": false,
            "required_load_mode": "mmap",
            "required_lazy_mode": "auto"
        }))
    }

    /// The hot plan for a device: cache-first where it was measured faster, else the static plan.
    pub fn plan_hot_for_device(
        tensors: &Value,
        kv_estimate_mib: u64,
        free_mib: u64,
        device: Option<&str>,
    ) -> Option<HotExpertPlan> {
        let override_value = if cfg!(test) {
            None
        } else {
            std::env::var(Self::HOT_PLAN_ENV).ok()
        };
        if Self::cache_first_layout(device, override_value.as_deref()) {
            let plan = Self::plan_hot_cache_first(
                tensors["weight_bytes"].as_u64()?.div_ceil(MIB),
                tensors["expert_bytes"].as_u64()?.div_ceil(MIB),
                tensors["expert_layers"].as_u64()?,
                kv_estimate_mib,
                free_mib,
            );
            if let Some(mut plan) = plan {
                if let Some(map) = tensors
                    .get("expert_bytes_by_layer")
                    .filter(|v| !v.is_null())
                {
                    let sizes = Self::expert_prefix_sizes(
                        map.as_object()?,
                        tensors["expert_layers"].as_u64()?,
                        tensors["expert_bytes"].as_u64()?,
                    )?;
                    plan.cpu_expert_layers = sizes.last()?.0.checked_add(1)?;
                    // Round the actual remainder, not the difference of two rounded sizes.
                    plan.gpu_weight_mib = tensors["weight_bytes"]
                        .as_u64()?
                        .checked_sub(tensors["expert_bytes"].as_u64()?)?
                        .div_ceil(MIB);
                    plan.host_expert_mib = tensors["expert_bytes"].as_u64()?.div_ceil(MIB);
                    let spare = free_mib
                        .checked_sub(plan.reserve_mib)?
                        .checked_sub(plan.gpu_weight_mib)?;
                    plan.cache_mib = spare.min(
                        plan.host_expert_mib
                            .saturating_mul(HOT_CACHE_FRACTION_PERCENT)
                            / 100,
                    ) / HOT_CACHE_STEP_MIB
                        * HOT_CACHE_STEP_MIB;
                    if plan.cache_mib < HOT_CACHE_MIN_MIB {
                        return None;
                    }
                }
                return Some(plan);
            }
        }
        Self::plan_hot_from_tensors(tensors, kv_estimate_mib, free_mib)
    }

    /// Sort by actual numeric transformer layer IDs. Dense layers may precede
    /// or separate MoE layers. Canonical keys, count and total bytes must agree.
    fn expert_prefix_sizes(
        map: &serde_json::Map<String, Value>,
        count: u64,
        expected: u64,
    ) -> Option<Vec<(u64, u64)>> {
        if count == 0 || count > 1_000_000 || map.len() as u64 != count {
            return None;
        }
        let mut sizes = Vec::with_capacity(map.len());
        let mut sum = 0u64;
        for (key, value) in map {
            let index = key.parse::<u64>().ok()?;
            if index >= 1_000_000 || key != &index.to_string() {
                return None;
            }
            let bytes = value.as_u64()?;
            if bytes == 0 {
                return None;
            }
            sum = sum.checked_add(bytes)?;
            sizes.push((index, bytes));
        }
        if sum != expected {
            return None;
        }
        sizes.sort_unstable_by_key(|x| x.0);
        Some(sizes)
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
        if expert_bytes > weight_bytes {
            return None;
        }
        let sizes = Self::expert_prefix_sizes(layer_bytes, n_layers, expert_bytes)?;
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
        for (index, bytes) in sizes {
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
                cpu_expert_layers: index + 1,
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

    /// Scalar geometry for a single GGUF architecture. Never mix metadata
    /// from different namespaces or treat zero/invalid dimensions as a fit.
    fn kv_geometry(metadata: &Value) -> Option<(u64, u64, u64)> {
        let meta = metadata.as_object()?;
        let arch = match meta.get("general.architecture") {
            Some(value) => value.as_str()?,
            None => {
                let mut prefixes = meta
                    .keys()
                    .filter_map(|key| key.strip_suffix(".block_count"));
                let prefix = prefixes.next()?;
                if prefixes.next().is_some() {
                    return None;
                }
                prefix
            }
        };
        let count = |suffix: &str| {
            meta.get(&format!("{arch}.{suffix}"))?
                .as_u64()
                .filter(|&n| n > 0)
        };
        let head_dim = || {
            let embed = count("embedding_length")?;
            let heads = count("attention.head_count")?;
            (embed % heads == 0 && embed >= heads).then(|| embed / heads)
        };
        let length = |suffix: &str| {
            if meta.contains_key(&format!("{arch}.{suffix}")) {
                count(suffix)
            } else {
                head_dim()
            }
        };
        let layers = count("block_count")?;
        let heads = count("attention.head_count_kv")?;
        let key = heads.saturating_mul(length("attention.key_length")?);
        let value = heads.saturating_mul(length("attention.value_length")?);
        Some((layers, key, value))
    }

    /// F16 cache estimate for placement. Retains the established fallback
    /// and conservative full-context budget; never credits low-bit savings.
    pub fn kv_estimate_mib(metadata: &Value, context: u64) -> (u64, &'static str) {
        let Some((layers, key, value)) = Self::kv_geometry(metadata) else {
            return (HOT_KV_FALLBACK_MIB, "fallback");
        };
        let bytes = layers
            .saturating_mul(context)
            .saturating_mul(key.saturating_add(value))
            .saturating_mul(2);
        (bytes.div_ceil(MIB), "gguf_attention_geometry")
    }

    /// Informational payload comparison only. GGML Q8_0 uses 34 bytes
    /// per 32 elements; Q4_0 uses 18. Runtime padding and workspaces excluded.
    pub fn kv_payload_plan(metadata: &Value, context: u64) -> Option<Value> {
        let (layers, key, value) = Self::kv_geometry(metadata)?;
        let payload = |k: (u64, u64), v: (u64, u64)| -> Option<u64> {
            if key % k.0 != 0 || value % v.0 != 0 {
                return None;
            }
            (key / k.0)
                .checked_mul(k.1)?
                .checked_add((value / v.0).checked_mul(v.1)?)?
                .checked_mul(layers)?
                .checked_mul(context)
        };
        let f16 = (1, 2);
        let q8 = (32, 34);
        let q4 = (32, 18);
        Some(json!({
            "context_tokens": context,
            "payload_only": true,
            "placement_attested": false,
            "f16_f16_bytes": payload(f16, f16)?,
            "q8_0_q8_0_bytes": payload(q8, q8),
            "q8_0_q4_0_bytes": payload(q8, q4),
            "q4_0_q4_0_bytes": payload(q4, q4),
        }))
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
        if cfg!(target_os = "linux")
            && tier2_ram_mib.is_none()
            && plan.host_expert_mib == expert_mib
        {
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
                "kv_payload_plan": Self::kv_payload_plan(&evidence["model"]["metadata"], context),
                "gpu_reserve_mib": hot_gpu_reserve_mib(free),
                "planned_cpu_expert_layers": plan.cpu_expert_layers,
                "planned_cpu_transformer_prefix": plan.cpu_expert_layers,
                "planned_host_expert_mib": host_expert_mib,
                "native_moe_cache_requested": plan.cache_mib > 0,
                "native_moe_cache_budget_mib": plan.cache_mib,
                "native_moe_ram_mib": tier2_ram_mib.filter(|_| OversizeStore::current() == OversizeStore::Arena),
                "os_page_cache_budget_estimate_mib": tier2_ram_mib.filter(|_| OversizeStore::current() == OversizeStore::PageCache),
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
                    !psi.is_some_and(
                        |pressure| pressure >= 10.0 || (available < 16_384 && pressure >= 1.0)
                    ),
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
pub fn moe_vram_prefetch_env(
    device: &str,
    experts_ram_resident: bool,
    host_expert_mib: u64,
) -> Option<Vec<(OsString, OsString)>> {
    let opted_out = std::env::var("TWAROK_MOE_PREFETCH")
        .map(|v| v == "0")
        .unwrap_or(false);
    if opted_out || !device.starts_with("CUDA") || !experts_ram_resident || host_expert_mib == 0 {
        return None;
    }
    let pinned_mib = host_expert_mib + host_expert_mib / 10 + 1024; // experts + 10 % + 1 GiB for the engine's own host buffers
    Some(vec![
        (
            OsString::from("LLAMA_MOE_VRAM_PREFETCH"),
            OsString::from("1"),
        ),
        (
            OsString::from("GGML_CUDA_MAX_PINNED_MB"),
            OsString::from(pinned_mib.to_string()),
        ),
    ])
}

#[cfg(test)]
mod tests;
