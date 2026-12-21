//! `twarok smoke`: an explicitly owned, bounded real-model run with
//! direct-versus-gateway output checks and a receipt.

#[allow(unused_imports)]
use super::managed::*;
#[allow(unused_imports)]
use super::native_log::*;
#[allow(unused_imports)]
use super::process::*;
#[allow(unused_imports)]
use super::watchdog::*;
use super::*;

#[derive(Debug, Clone)]
pub struct SmokeOptions {
    pub model_id: String,
    pub max_model_mib: u64,
    pub startup_seconds: u64,
    pub generation_seconds: u16,
    pub gpu_headroom_mib: u64,
    pub runs: u8,
    pub streaming: bool,
    pub require_gpu_evidence: bool,
    pub memory_profile: MemoryProfile,
    pub workload: acceptance::BenchWorkload,
    pub max_tokens: u16,
    pub min_completion_tokens: u16,
}

/// The owned native process must advertise the caller's selected model ID.
/// This helper only prepares arguments; it does not start a backend.
pub(super) fn smoke_arguments(
    backend: &Backend,
    model_id: &str,
    memory_profile: MemoryProfile,
) -> Result<Vec<OsString>> {
    let mut args = backend.arguments_for_profile(memory_profile)?;
    args.extend([
        OsString::from("--alias"),
        OsString::from(model_id),
        OsString::from("--reasoning"),
        OsString::from("off"),
        OsString::from("--reasoning-budget"),
        OsString::from("0"),
    ]);
    Ok(args)
}

/// Explicit, temporary model smoke run: owns one native process and a private proxy.
/// This is never invoked by the default model-free regression tests.
pub async fn smoke(requested: Backend, options: SmokeOptions) -> Result<Value> {
    smoke_inner(requested, options, None).await
}

pub(super) async fn smoke_inner(
    requested: Backend,
    options: SmokeOptions,
    policy: Option<crate::expert_tuning::Policy>,
) -> Result<Value> {
    let SmokeOptions {
        model_id,
        max_model_mib,
        startup_seconds,
        generation_seconds,
        gpu_headroom_mib,
        runs,
        streaming,
        require_gpu_evidence,
        memory_profile,
        workload,
        max_tokens,
        min_completion_tokens,
    } = options;
    ensure!(
        (1..=if memory_profile.native_auto_fit() || memory_profile.plans_gpu_placement() {
            262_144
        } else {
            4096
        })
            .contains(&max_model_mib),
        "model size limit must be 1..4096 MiB, or 1..262144 MiB for explicit tiered or hot-expert mode"
    );
    ensure!(
        (5..=600).contains(&startup_seconds),
        "startup timeout must be 5..600 seconds"
    );
    ensure!((1..=5).contains(&runs), "smoke runs must be 1..5");
    ensure!(
        (1..=2048).contains(&max_tokens),
        "smoke max_tokens must be 1..2048"
    );
    if workload == acceptance::BenchWorkload::LongDecode {
        ensure!(streaming, "long-decode smoke requires streaming");
        ensure!(
            min_completion_tokens >= 64 && min_completion_tokens <= max_tokens,
            "long-decode smoke requires min_completion_tokens in 64..max_tokens"
        );
    }
    ensure!(
        (5..=300).contains(&generation_seconds),
        "generation timeout must be 5..300 seconds"
    );
    ensure!(
        (256..=65536).contains(&gpu_headroom_mib),
        "GPU headroom must be 256..65536 MiB"
    );
    ensure!(
        !model_id.trim().is_empty()
            && model_id.len() <= 256
            && !model_id.chars().any(char::is_control),
        "invalid model identifier"
    );

    // Check model metadata and native backend compatibility before reserving ports.
    let (mut backend, evidence) = requested.preflight().await?;
    ensure!(
        !require_gpu_evidence
            || (backend.device.is_some() && (backend.gpu_layers > 0 || memory_profile.native_auto_fit())),
        "strict GPU evidence requires a selected GPU and either positive layers or native tiered fit"
    );
    let model_bytes = gguf::model_total_bytes(&backend.model)?;
    ensure!(
        model_bytes <= max_model_mib.saturating_mul(1024 * 1024),
        "model exceeds explicit smoke-test size ceiling"
    );
    let profile = memory_profile.prepare(&evidence, model_bytes).await?;
    // A hot-expert plan that kept every layer on the GPU requests no cache, so
    // only a requested (positive) budget must show up as a native allocation.
    let cache_requested = profile.receipt["native_moe_cache_budget_mib"]
        .as_u64()
        .is_some_and(|mib| mib > 0);
    // Force explicit exact routing and require actual native expert-cache
    // allocation. No tuning run is permitted on a dense or all-resident model.
    let tuning = if let Some(policy) = policy {
        ensure!(
            memory_profile.native_moe_cache() && cache_requested,
            "expert sweep requires a positive native expert cache"
        );
        let caps = &evidence["backend"]["capabilities"];
        ensure!(
            caps["moe_cache_route_j"] == true,
            "cannot force exact routing"
        );
        let mut launch = ServingOptions {
            moe_cache_cpu_share: Some(policy.cpu_share()),
            moe_prefetch: Some(policy.prefetch),
            ..Default::default()
        }
        .prepare(caps)?;
        // Retain the measured Q16 value, rather than the normal serving CLI's
        // rounded decimal representation. Capability validation is unchanged.
        let index = launch
            .args
            .iter()
            .position(|a| a == "--moe-cache-cpu-share")
            .context("missing measured CPU-share flag")?;
        launch.args[index + 1] = policy.cpu_share().to_string().into();
        // The same resolved placement and runtime settings must be used in
        // every trial, even if free memory fluctuates between launches.
        let fingerprint = crate::native_integrity::sha256_hex(
            format!(
                "{:?}|{:?}|{:?}|{:?}|{}|{}",
                profile.args,
                profile.env,
                backend.device,
                backend.kind,
                backend.context_size,
                backend.gpu_layers
            )
            .as_bytes(),
        );
        Some((launch, fingerprint))
    } else {
        None
    };
    // Applies to the standard baseline as well: a manual smoke must not
    // overcommit the host just because the opt-in profile is disabled.
    let pressure_before = MemoryProfile::smoke_headroom(model_bytes, memory_profile)?;
    let gpu_gate = gpu_memory_gate(
        &evidence,
        backend.device.as_deref(),
        model_bytes,
        gpu_headroom_mib,
        memory_profile,
    )?;

    // Both ports are OS-chosen ephemeral loopback listeners. No live port is reused.
    let gateway_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .context("cannot reserve temporary gateway port")?;
    let gateway_port = gateway_listener.local_addr()?.port();
    let reservation = std::net::TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
        .context("cannot reserve temporary backend port")?;
    backend.port = reservation.local_addr()?.port();
    let config = Config::new(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, gateway_port)),
        &format!("http://127.0.0.1:{}", backend.port),
    )?;
    let router = proxy::router(&config)?;
    let mut command = Command::new(&backend.server);
    configure_child_command(&mut command);
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    command
        .args(smoke_arguments(&backend, &model_id, memory_profile)?)
        .args(&profile.args)
        .envs(profile.env.iter().map(|(key, value)| (key, value)));
    if let Some((launch, _)) = &tuning {
        command
            .args(&launch.args)
            .args(["--moe-cache-route-j", "0"]);
    }
    drop(reservation);

    let mut child = command
        .spawn()
        .context("cannot spawn selected inference backend")?;
    let stdout = child
        .stdout
        .take()
        .context("cannot capture native stdout")?;
    let stderr = child
        .stderr
        .take()
        .context("cannot capture native stderr")?;
    let stdout_capture = tokio::spawn(capture_native_output(stdout));
    let stderr_capture = tokio::spawn(capture_native_output(stderr));
    let containment = match contain_child(&child, None) {
        Ok(value) => value,
        Err(error) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(error);
        }
    };
    #[cfg(windows)]
    if !containment.armed() {
        let _ = child.start_kill();
        let _ = child.wait().await;
        bail!("native process containment is unavailable");
    }

    let start = Instant::now();
    let ready = monitored_ready(
        wait_ready(&mut child, backend.port, startup_seconds),
        watch_owned_moe_memory(),
        memory_profile.native_moe_cache(),
    )
    .await;
    if let Err(error) = ready {
        let _ = child.start_kill();
        let _ = child.wait().await;
        drop(containment);
        // Preserve a bounded, whitelisted failure classification rather than
        // discarding all evidence or exposing raw native logs/model paths.
        let mut diagnostic = stdout_capture
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();
        if let Some(stderr) = stderr_capture.await.ok().and_then(Result::ok) {
            diagnostic.merge(stderr);
        }
        let category = diagnostic.native_failure_class.unwrap_or("unclassified");
        bail!("owned native startup failed (diagnostic={category}): {error}");
    }
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    let pressure_at_ready = crate::memory::observe(200).ok();
    // Query WDDM only for this owned child, after native model readiness.
    // Native model memory planning is not equivalent to actual GPU allocation.
    #[cfg(windows)]
    let gpu_process_memory_mib: Option<u64> = if backend.device.is_some() {
        match child.id() {
            Some(pid) => {
                tokio::task::spawn_blocking(move || crate::windows_gpu::largest_dedicated_mib(pid))
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .flatten()
            }
            None => None,
        }
    } else {
        None
    };
    #[cfg(not(windows))]
    let gpu_process_memory_mib: Option<u64> = None;
    let options = BenchOptions {
        direct: format!("http://127.0.0.1:{}", backend.port),
        gateway: format!("http://127.0.0.1:{gateway_port}"),
        model: model_id,
        runs,
        warmups: 1,
        max_tokens,
        streaming,
        generation_seconds,
        reasoning_strength: None,
        workload,
        min_completion_tokens,
    };

    // Bench executes against our child and our gateway only. No unrelated process
    // can claim ownership after readiness; exit/cancellation stops the owned child.
    let result: Result<Value> = tokio::select! {
        value = async {
            if tuning.is_some() { acceptance::bench_for_tuning(options).await }
            else { acceptance::bench(options).await }
        } => value,
        error = axum::serve(gateway_listener, router) => {
            match error {
                Ok(()) => Err(anyhow::anyhow!("temporary gateway closed unexpectedly")),
                Err(error) => Err(error.into()),
            }
        }
        status = child.wait() => {
            Err(anyhow::anyhow!("native backend exited during inference: {}", status?))
        }
        _ = tokio::signal::ctrl_c() => {
            Err(anyhow::anyhow!("smoke test interrupted"))
        }
        pressure = watch_owned_moe_memory(), if memory_profile.native_moe_cache() => {
            pressure.and(Err(anyhow::anyhow!("owned MoE smoke memory monitor exited unexpectedly")))
        }
    };

    let child_memory = child_memory_stats(&child);
    // This is a second snapshot, not a measured peak. Never reuse it as
    // qualified peak-device evidence in the persistent tuner.
    #[cfg(windows)]
    let tuning_gpu_end = if tuning.is_some() {
        match child.id() {
            Some(pid) => {
                tokio::task::spawn_blocking(move || crate::windows_gpu::largest_dedicated_mib(pid))
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .flatten()
            }
            None => None,
        }
    } else {
        None
    };
    #[cfg(not(windows))]
    let tuning_gpu_end: Option<u64> = None;
    let pressure_after_inference = crate::memory::observe(200).ok();
    let _ = child.start_kill();
    let _ = child.wait().await;
    drop(containment);
    let mut offload = stdout_capture
        .await
        .context("native stdout collector failed")??;
    offload.merge(
        stderr_capture
            .await
            .context("native stderr collector failed")??,
    );
    let mut report = result?;
    report["schema"] = json!("twarok.managed_smoke.v1");
    if let Some((_, fingerprint)) = tuning {
        report["_tuning_placement_fingerprint"] = json!(fingerprint);
        report["_tuning_gpu_end_mib"] = json!(tuning_gpu_end);
    }
    report["model_bytes"] = json!(model_bytes);
    report["startup_ms"] = json!(load_ms);
    report["backend_kind"] = json!(format!("{:?}", backend.kind).to_lowercase());
    report["gpu_preflight"] = gpu_gate;
    report["memory_profile_preflight"] = profile.receipt;
    report["peak_child_rss_kib"] = json!(child_memory.peak_rss_kib);
    report["peak_child_commit_mib"] = json!(child_memory.peak_commit_mib);
    report["memory_observations"] = json!({
        "before_owned_launch": pressure_before,
        "after_model_ready": pressure_at_ready,
        "after_inference_before_child_exit": pressure_after_inference,
        "note": "System-wide snapshots may reflect other workloads. Windows peak child commit is PSAPI peak PagefileUsage (commit charge, NOT disk pagefile bytes). Peak working set is physical RAM resident at a point in time, not total private commit. Absent measurements stay null."
    });
    report["native_process_stopped"] = json!(true);
    report["native_gpu_offload"] = offload.receipt();
    if let Some(budget) =
        MemoryProfile::qwen4_ple_budget(&evidence["model"], &evidence["backend"]["capabilities"])
    {
        let expected = budget["layer_embedding_bytes"].as_u64();
        let observed = report["native_gpu_offload"]["ple_mapped_bytes_reported"].as_u64();
        report["ple_mapping"] = json!({
            "expected_bytes": expected,
            "native_reported_mapped_bytes": observed,
            "matches_catalog": expected.is_some() && expected == observed,
            "source": "owned_native_loader_mapping_log",
            "note": "Matches file-backed CPU tensor mapping only; does not prove peak RSS, SSD traffic, GPU allocations or numerical parity."
        });
    }
    report["gpu_process_memory"] = json!({
        "source": if cfg!(windows) { "windows_wddm_pdh_owned_process" } else { "not_available" },
        "largest_adapter_dedicated_mib": gpu_process_memory_mib,
        "positive_gpu_allocation_measured": gpu_process_memory_mib.is_some_and(|mib| mib >= 256),
        "note": "OS counter for dedicated GPU memory allocated to the owned process; not independent proof that every layer or kernel executed on the selected adapter. Adapter identity is not attested by this counter."
    });
    report["note"] = json!("Opt-in owned local backend smoke; optional backend timing and owned-child peak RSS are recorded. Neither is GPU usage proof. No source paths, model IDs, output or endpoints recorded.");
    if workload == acceptance::BenchWorkload::Arithmetic {
        ensure!(
            report["all_output_pairs_match"] == json!(true),
            "direct and gateway generated different output"
        );
    } else {
        acceptance::enforce_long_decode(&report)?;
    }
    if require_gpu_evidence {
        ensure!(
            report["native_gpu_offload"]["positive_gpu_offload_reported"] == true
                || report["gpu_process_memory"]["positive_gpu_allocation_measured"] == true,
            "strict GPU evidence gate failed: no native layer-offload report or measured owned-process GPU allocation"
        );
    }
    if memory_profile.native_moe_cache() && cache_requested {
        ensure!(
            report["native_gpu_offload"]["positive_moe_cache_allocation_reported"] == true,
            "MoE cache smoke refused success: native backend did not report a positive GPU expert-cache allocation"
        );
    }
    Ok(report)
}
