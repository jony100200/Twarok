use super::*;

#[test]
fn moe_vram_prefetch_only_on_cuda_with_ram_resident_experts() {
    let env = moe_vram_prefetch_env("CUDA0", true, 16_000).expect("CUDA + RAM-resident experts");
    assert!(env
        .iter()
        .any(|(k, v)| k == "LLAMA_MOE_VRAM_PREFETCH" && v == "1"));
    assert!(env
        .iter()
        .any(|(k, v)| k == "GGML_CUDA_MAX_PINNED_MB" && v == "18624"));
    assert!(
        moe_vram_prefetch_env("CUDA0", false, 16_000).is_none(),
        "disk-streamed experts: off"
    );
    assert!(
        moe_vram_prefetch_env("Vulkan0", true, 16_000).is_none(),
        "Vulkan: off"
    );
    assert!(
        moe_vram_prefetch_env("SYCL0", true, 16_000).is_none(),
        "SYCL: off"
    );
    assert!(
        moe_vram_prefetch_env("CUDA0", true, 0).is_none(),
        "no host experts: off"
    );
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
fn qwen4_ple_candidate_fits_only_with_valid_exact_expert_map() {
    let mut model = json!({
        "metadata":{"general.architecture":"qwen4exp"},
        "tensors":{"sizes_complete":true,"weight_bytes":48_000*MIB,
            "layer_embedding_bytes":20_000*MIB,"expert_bytes":24_000*MIB,
            "expert_layers":3,"expert_bytes_by_layer":{
                "0":8_000*MIB,"1":8_000*MIB,"2":8_000*MIB
            }}
    });
    let flags = json!({"lazy_mode":true,"load_mode":true,"n_cpu_moe":true,"moe_cache_mib":true});
    assert!(
        MemoryProfile::plan_hot_for_device(&model["tensors"], 512, 16_000, Some("CUDA0")).is_none()
    );
    let candidate =
        MemoryProfile::qwen4_ple_hot_candidate(&model, &flags, 512, 16_000, Some("CUDA0")).unwrap();
    assert!(candidate["gpu_total_mib"].as_u64().unwrap() <= 16_000);
    assert_eq!(candidate["launch_admitted"], false);
    assert_eq!(candidate["ple_bytes"], 20_000 * MIB);
    model["tensors"]["expert_bytes_by_layer"]["0"] = json!(7_000 * MIB);
    assert!(
        MemoryProfile::qwen4_ple_hot_candidate(&model, &flags, 512, 16_000, Some("CUDA0"))
            .is_none()
    );
}

#[test]
fn qwen4_ple_budget_is_separate_and_never_assumed_qualified() {
    let mut model = json!({
        "metadata":{"general.architecture":"qwen4exp"},
        "tensors":{"sizes_complete":true,"weight_bytes":48_000*MIB,
            "layer_embedding_bytes":20_000*MIB,"expert_bytes":24_000*MIB}
    });
    let flags = json!({"lazy_mode":true,"load_mode":true});
    let budget = MemoryProfile::qwen4_ple_budget(&model, &flags).unwrap();
    assert_eq!(budget["main_weight_bytes"], 28_000 * MIB);
    assert_eq!(budget["non_expert_main_bytes"], 4_000 * MIB);
    assert_eq!(budget["placement_attested"], false);
    assert!(MemoryProfile::qwen4_ple_budget(&model, &json!({"lazy_mode":true})).is_none());
    model["tensors"]["expert_bytes"] = json!(29_000 * MIB);
    assert!(MemoryProfile::qwen4_ple_budget(&model, &flags).is_none());
    model["tensors"]["expert_bytes"] = json!(24_000 * MIB);
    model["tensors"]["layer_embedding_bytes"] = json!(4096 * MIB);
    assert!(MemoryProfile::qwen4_ple_budget(&model, &flags).is_none());
    model["tensors"]["layer_embedding_bytes"] = json!(20_000 * MIB);
    model["metadata"]["general.architecture"] = json!("gemma3n");
    assert!(MemoryProfile::qwen4_ple_budget(&model, &flags).is_none());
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
fn kv_payload_plan_matches_ggml_block_sizes_and_rejects_invalid_geometry() {
    let mut meta = json!({
        "general.architecture": "llama",
        "llama.block_count": 30,
        "llama.attention.head_count_kv": 3,
        "llama.attention.key_length": 64,
        "llama.attention.value_length": 64,
        "aaa.block_count": 1,
        "aaa.attention.head_count_kv": 1
    });
    let plan = MemoryProfile::kv_payload_plan(&meta, 4096).unwrap();
    assert_eq!(plan["f16_f16_bytes"], 94371840u64);
    assert_eq!(plan["q8_0_q8_0_bytes"], 50135040u64);
    assert_eq!(plan["q8_0_q4_0_bytes"], 38338560u64);
    assert_eq!(plan["q4_0_q4_0_bytes"], 26542080u64);
    assert_eq!(plan["placement_attested"], false);
    assert_eq!(
        MemoryProfile::kv_estimate_mib(&meta, 4096),
        (90, "gguf_attention_geometry")
    );
    meta["llama.attention.key_length"] = json!(65);
    let plan = MemoryProfile::kv_payload_plan(&meta, 4096).unwrap();
    assert!(plan["q8_0_q4_0_bytes"].is_null());
    meta["llama.attention.key_length"] = json!(0);
    assert!(MemoryProfile::kv_payload_plan(&meta, 4096).is_none());
    assert_eq!(
        MemoryProfile::kv_estimate_mib(&meta, 4096),
        (HOT_KV_FALLBACK_MIB, "fallback")
    );
    meta["llama.attention.key_length"] = json!(64);
    assert!(MemoryProfile::kv_payload_plan(&meta, u64::MAX).is_none());
    meta["llama.attention.head_count_kv"] = json!(u64::MAX);
    assert!(MemoryProfile::kv_payload_plan(&meta, 4096).is_none());
    assert_eq!(
        MemoryProfile::kv_estimate_mib(&meta, 4096).0,
        u64::MAX.div_ceil(MIB)
    );
    meta["llama.attention.head_count_kv"] = json!(3);
    meta.as_object_mut().unwrap().remove("general.architecture");
    assert!(MemoryProfile::kv_payload_plan(&meta, 4096).is_none());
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
    let windows = json!({"os":"windows","physical_available_mib":8000,"commit_headroom_mib":7800});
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
    assert_eq!(
        OversizeStore::choose(Some("arena"), true),
        OversizeStore::Arena
    );
    assert_eq!(
        OversizeStore::choose(Some(" Page-Cache "), false),
        OversizeStore::PageCache
    );
    assert_eq!(
        OversizeStore::choose(Some("nonsense"), true),
        OversizeStore::PageCache
    );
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
    assert!(MemoryProfile::cache_first_layout(
        Some("SYCL0"),
        Some("cache-first")
    ));
    assert!(!MemoryProfile::cache_first_layout(
        Some("CUDA0"),
        Some("static")
    ));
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

#[test]
fn dense_and_nonconsecutive_layers_preserve_native_prefix_semantics() {
    let tensors = json!({
        "weight_bytes":10_000*MIB, "expert_bytes":6_000*MIB, "expert_layers":3,
        "expert_bytes_by_layer":{"2":1_000*MIB,"5":4_000*MIB,"10":1_000*MIB}
    });
    let p = MemoryProfile::plan_hot_from_tensors(&tensors, 0, 8_000).unwrap();
    assert_eq!(p.cpu_expert_layers, 6);
    assert_eq!(p.host_expert_mib, 5_000);
    assert_eq!(p.gpu_weight_mib, 5_000);
    assert_eq!(p.cache_mib, 2_304);
    let c = MemoryProfile::plan_hot_for_device(&tensors, 0, 8_000, Some("CUDA0")).unwrap();
    assert_eq!(c.cpu_expert_layers, 11);
    assert_eq!(c.host_expert_mib, 6_000);
    let mut bad = tensors.clone();
    bad["expert_bytes_by_layer"]
        .as_object_mut()
        .unwrap()
        .remove("2");
    bad["expert_bytes_by_layer"]["02"] = json!(1_000 * MIB);
    assert!(MemoryProfile::plan_hot_from_tensors(&bad, 0, 8_000).is_none());
    assert!(MemoryProfile::plan_hot_for_device(&bad, 0, 8_000, Some("CUDA0")).is_none());
}
