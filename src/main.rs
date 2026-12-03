use anyhow::Result;
use clap::Parser;
use std::path::{Path, PathBuf};
use twarok::{
    backend::{self, Backend},
    config::Config,
    execution_grant::ExecutionGrant,
    gguf,
    native_backend_probe::{self, BackendKind},
    proxy,
    serving::ServingOptions,
};

mod cli;
use cli::{Cli, Command};

fn backend(
    server: PathBuf,
    model: PathBuf,
    port: u16,
    context_size: u32,
    gpu_layers: u32,
    device: Option<String>,
    kind: BackendKind,
) -> Backend {
    Backend {
        server,
        model,
        port,
        context_size,
        gpu_layers,
        device,
        kind,
    }
}

// Large multi-command dispatch futures can exceed the Windows 1 MiB main
// thread stack in unoptimised builds. Run the existing Tokio entry point on a
// bounded Rust-owned stack, including --help paths that construct the parser.
fn main() -> Result<()> {
    let worker = std::thread::Builder::new()
        .name("twarok-entry".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(run_main)?;
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("Twarok entry thread panicked"))?
}

#[tokio::main]
async fn run_main() -> Result<()> {
    Box::pin(dispatch(Cli::parse().command)).await
}

async fn dispatch(command: Command) -> Result<()> {
    match command {
        Command::Memory { sample_ms } => {
            let report = twarok::memory::observe(sample_ms)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Serve {
            listen,
            upstream,
            max_in_flight,
            upstream_timeout_seconds,
            stream_idle_seconds,
            grant_file,
        } => {
            let config = Config::new(listen, &upstream)?;
            let grant = grant_file
                .as_deref()
                .map(|path| ExecutionGrant::load(path, &config.upstream))
                .transpose()?;
            let router = proxy::router_with_grant(
                &config,
                proxy::ProxyLimits {
                    max_in_flight,
                    upstream_timeout_seconds,
                    stream_idle_seconds,
                },
                grant,
            )?;
            let listener = tokio::net::TcpListener::bind(config.listen).await?;
            println!("Twarok proxy listening on {}", config.listen);
            axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await?;
        }
        Command::GrantCheck { file, upstream } => {
            let config = Config::new("127.0.0.1:8098".parse()?, &upstream)?;
            let grant = ExecutionGrant::load(&file, &config.upstream)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "schema": "twarok.grant_check.v1",
                    "valid": true,
                    "max_in_flight": grant.max_in_flight,
                    "note": "Local grant format and lifetime verified; no backend/model hash, actual model or GPU lease was independently verified."
                }))?
            );
        }
        Command::Doctor {
            server,
            model,
            context_size,
            upstream,
            device,
            json,
        } => {
            let report = twarok::doctor::run(twarok::doctor::DoctorOptions {
                server,
                model,
                context: context_size,
                upstream,
                device,
            })
            .await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report.to_json())?);
            } else {
                print!("{}", report.text());
            }
            if report.worst == Some(twarok::doctor::Verdict::Fail) {
                std::process::exit(1);
            }
        }
        Command::NativeBundle {
            bundle,
            root,
            apply,
        } => {
            let report = if apply {
                twarok::native_apply::apply(&root, &bundle)?
            } else {
                twarok::native_bundle::verify(&root, &bundle)?
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::NativeRecover {
            journal,
            root,
            restore,
        } => {
            let report = if restore {
                twarok::native_recover::restore(&root, &journal)?
            } else {
                twarok::native_recover::inspect(&root, &journal)?
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::ReleaseBuild {
            host,
            native_dir,
            output_dir,
            platform,
            variant,
            runtime_dir,
            runtime_lib,
            root,
        } => {
            let req = twarok::release_bundle::BuildRequest {
                root,
                host,
                native_dir,
                output_dir,
                platform,
                variant,
                runtime_dirs: runtime_dir,
                runtime_libs: runtime_lib,
            };
            // The ZIP codec has deeper stacks than the standard Windows main
            // thread reserve. Keep the blocking, bounded archive operation on
            // an explicit Rust worker without blocking an async executor thread.
            let worker = std::thread::Builder::new()
                .name("twarok-release-builder".into())
                .stack_size(8 * 1024 * 1024)
                .spawn(move || twarok::release_bundle::build(&req))?;
            let report = worker
                .join()
                .map_err(|_| anyhow::anyhow!("release worker panicked"))??;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::ReleaseVerify { archive } => {
            let worker = std::thread::Builder::new()
                .name("twarok-release-verifier".into())
                .stack_size(8 * 1024 * 1024)
                .spawn(move || twarok::release_bundle::verify_summary(&archive))?;
            let report = worker
                .join()
                .map_err(|_| anyhow::anyhow!("verification worker panicked"))??;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::ReleaseFirstRun {
            archive,
            timeout_seconds,
            model,
            execute_model: _,
            backend,
            device,
            gpu_layers,
            max_model_mib,
            model_timeout_seconds,
        } => {
            let worker = std::thread::Builder::new()
                .name("twarok-first-run".into())
                .stack_size(8 * 1024 * 1024)
                .spawn(move || {
                    if let Some(model) = model {
                        twarok::release_first_run::bootstrap_with_model(
                            &archive,
                            timeout_seconds,
                            twarok::release_first_run::FirstTokenOptions {
                                model,
                                backend,
                                device,
                                gpu_layers,
                                max_model_mib,
                                model_timeout_seconds,
                            },
                        )
                    } else {
                        twarok::release_first_run::bootstrap(&archive, timeout_seconds)
                    }
                })?;
            let receipt = worker
                .join()
                .map_err(|_| anyhow::anyhow!("bootstrap worker panicked"))?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            anyhow::ensure!(
                receipt["verdict"] == "PASS",
                "release first-run bootstrap failed"
            );
        }
        Command::NativeSnapshot { root } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&twarok::native_integrity::snapshot_report(&root)?)?
            );
        }
        Command::NativeParity {
            root,
            require_complete,
        } => {
            let report = twarok::native_integrity::parity_report(&root)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if require_complete && report["source_parity"] != "PASS" {
                anyhow::bail!("native source parity incomplete");
            }
        }
        Command::ReleasePeImports { archive } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&twarok::windows_imports::audit_release(&archive)?)?
            );
        }
        Command::RepositoryPrivacy {
            root,
            history,
            secrets,
        } => {
            let mut findings = twarok::repository_privacy::verify(&root)?;
            if history {
                findings.extend(twarok::repository_privacy::verify_history_paths(&root)?);
            }
            if secrets {
                let report = twarok::repository_privacy::verify_history_secrets(&root)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                anyhow::ensure!(
                    report["verdict"] == "PASS",
                    "Historical secret-content gate HOLD: redacted rule counts above"
                );
            }
            if findings.is_empty() {
                println!(
                    "Repository privacy gate PASS: tracked paths, public guides{} verified",
                    if history {
                        ", reachable Git history filenames"
                    } else {
                        ""
                    }
                );
            } else {
                for finding in &findings {
                    eprintln!("{finding}");
                }
                anyhow::bail!("Repository privacy gate FAILED (rule identifiers only)");
            }
        }
        Command::Inspect { model } => {
            println!("{}", serde_json::to_string_pretty(&gguf::inspect(&model)?)?);
        }
        Command::TrellisLinear {
            model,
            weight,
            input,
        } => {
            use std::io::Read;
            const MAX_INPUT: u64 = 1024 * 1024;
            let file = std::fs::File::open(input)?;
            let mut bytes = Vec::new();
            file.take(MAX_INPUT + 1).read_to_end(&mut bytes)?;
            anyhow::ensure!(
                bytes.len() as u64 <= MAX_INPUT,
                "linear input exceeds 1 MiB"
            );
            let input: Vec<f32> = serde_json::from_slice(&bytes)?;
            let output = gguf::trellis_linear(&model, &weight, &input)?;
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "schema":"twarok.trellis_linear.v1",
                    "mode":"cpu_reference_single_linear",
                    "output":output,
                    "full_model_inference":false
                }))?
            );
        }
        Command::Eval {
            url,
            model,
            max_tokens,
            concurrency,
            timeout_seconds,
            pid,
            execute,
        } => {
            anyhow::ensure!(
                execute,
                "eval sends live completion prompts; pass --execute explicitly"
            );
            let report = twarok::model_evaluation::run(twarok::model_evaluation::EvalOptions {
                url,
                model,
                max_tokens,
                concurrency,
                timeout_seconds,
                pid,
            })
            .await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::ExpertTune {
            evidence,
            save_profile,
        } => {
            use twarok::expert_tuning::{Evidence, Selection};
            let evidence = Evidence::read(&evidence)?;
            let selection = evidence.choose()?;
            let (status, policy) = match selection {
                Selection::InsufficientBaseline => ("insufficient_baseline", None),
                Selection::KeepBaseline(p) => ("keep_baseline", Some(p)),
                Selection::MeasuredCandidate(p) => ("measured_candidate", Some(p)),
            };
            if let Some(path) = save_profile {
                evidence.save_new(&path)?;
            }
            let flags = policy.map(|p| {
                vec![
                    "--moe-cache-cpu-share".to_string(),
                    p.cpu_share().to_string(),
                    "--moe-prefetch".to_string(),
                    p.prefetch.to_string(),
                ]
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "schema": "twarok.expert_tuning.v1",
                    "status": status,
                    "flags": flags,
                    "measurement_provenance": "caller_supplied_not_attested",
                    "note": "Offline selection only; match the complete scope and verify backend support before applying flags."
                }))?
            );
        }
        Command::ExpertSweep {
            server,
            model,
            backend: kind,
            device,
            gpu_layers,
            context_size,
            max_model_mib,
            share_q16,
            prefetch,
            startup_seconds,
            generation_seconds,
            gpu_headroom_mib,
            host_limit_mib,
            device_limit_mib,
            execute,
        } => {
            anyhow::ensure!(
                execute,
                "expert-sweep launches six real model trials; pass --execute explicitly"
            );
            let requested = backend(
                server,
                model,
                1,
                context_size,
                gpu_layers,
                Some(device),
                kind,
            );
            let receipt = backend::expert_sweep(
                requested,
                backend::SmokeOptions {
                    model_id: "expert-sweep".into(),
                    max_model_mib,
                    startup_seconds,
                    generation_seconds,
                    gpu_headroom_mib,
                    runs: 1,
                    streaming: true,
                    require_gpu_evidence: true,
                    memory_profile: twarok::memory_profile::MemoryProfile::GpuMoeHot,
                    workload: twarok::acceptance::BenchWorkload::LongDecode,
                    max_tokens: 192,
                    min_completion_tokens: 128,
                },
                twarok::expert_tuning::Policy {
                    share_q16,
                    prefetch,
                },
                host_limit_mib,
                device_limit_mib,
            )
            .await?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        Command::Calibrate {
            model,
            server,
            context_size,
            output,
        } => {
            let server_path = match server {
                Some(path) => Some(path),
                None => twarok::run::locate_server(None).ok(),
            };
            let report = twarok::hardware_calibration::probe_hardware_and_fit(
                &model,
                server_path.as_deref(),
                context_size,
                output.as_deref(),
            )
            .await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Connect {
            target,
            url,
            model,
            check,
            timeout_seconds,
        } => {
            let app = twarok::agent_client_config::ClientApp::parse(&target)?;
            let mut out = twarok::agent_client_config::render_snippets(app, &url, &model)?;
            if check {
                let verified = twarok::agent_client_config::verify_live_endpoint(
                    &url,
                    &model,
                    timeout_seconds,
                )
                .await?;
                out["live_check"] = verified;
            }
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Command::Batch {
            url,
            model,
            input,
            output,
            concurrency,
            max_tokens,
            timeout_seconds,
            pid,
            execute,
        } => {
            anyhow::ensure!(
                execute,
                "batch drives live completions and writes JSONL output; pass --execute explicitly"
            );
            let report = twarok::batch::run(twarok::batch::BatchOptions {
                url,
                model,
                input,
                output,
                concurrency,
                max_tokens,
                timeout_seconds,
                pid,
            })
            .await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::ExpertMap {
            model,
            layer,
            expert,
            kind,
        } => {
            let index = gguf::expert_index(&model)?;
            let mut report = index.to_json();
            if let (Some(layer), Some(expert)) = (layer, expert) {
                let kinds = match kind.as_deref() {
                    None => gguf::ExpertKind::ALL.to_vec(),
                    Some(text) => vec![gguf::ExpertKind::parse(text)
                        .ok_or_else(|| anyhow::anyhow!("--kind must be up, gate or down"))?],
                };
                let mut ranges = serde_json::Map::new();
                for kind in kinds {
                    let range = index.expert_range(layer, kind, expert)?;
                    ranges.insert(
                        kind.name().to_string(),
                        serde_json::json!({"offset": range.offset, "bytes": range.bytes}),
                    );
                }
                report["selected"] =
                    serde_json::json!({"layer": layer, "expert": expert, "ranges": ranges});
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::IoProbe {
            file,
            expert,
            offset_mib,
            read_mib,
            chunk_kib,
            workers,
            budget_mib,
            execute,
            evict_page_cache,
            unbuffered,
            volume_read_bytes,
        } => {
            anyhow::ensure!(
                execute,
                "I/O probe reads file bytes; pass --execute explicitly"
            );
            if evict_page_cache {
                let _ = twarok::expert_io::evict_page_cache(&file);
            }
            let spans = if expert.is_empty() {
                let offset = offset_mib
                    .checked_mul(1024 * 1024)
                    .ok_or_else(|| anyhow::anyhow!("offset overflow"))?;
                let bytes = read_mib
                    .checked_mul(1024 * 1024)
                    .ok_or_else(|| anyhow::anyhow!("read length overflow"))?;
                vec![twarok::expert_io::ReadSpan { offset, bytes }]
            } else {
                expert_spans(&file, &expert)?
            };
            let chunk_bytes = chunk_kib
                .checked_mul(1024)
                .ok_or_else(|| anyhow::anyhow!("chunk overflow"))?;
            let budget_bytes = budget_mib
                .checked_mul(1024 * 1024)
                .ok_or_else(|| anyhow::anyhow!("budget overflow"))?;
            let report = twarok::expert_io::probe(
                &file,
                &spans,
                twarok::expert_io::IoConfig {
                    chunk_bytes,
                    workers,
                    budget_bytes,
                    unbuffered,
                    volume_read_bytes,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::RouteTrace {
            trace,
            experts,
            cache_entries,
            segment_callbacks,
        } => {
            let report = twarok::routing_trace::analyse(
                &trace,
                twarok::routing_trace::Options {
                    expert_count: experts,
                    cache_entries,
                    segment_lookups: segment_callbacks,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::RouteCacheCurve {
            trace,
            experts,
            expert_used,
            slots,
            expert_bytes,
        } => {
            let report = twarok::expert_cache_curve::analyse(
                &trace,
                &twarok::expert_cache_curve::Options {
                    expert_count: experts,
                    expert_used,
                    slots,
                    expert_bytes,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::ExpertKeep {
            trace,
            experts,
            expert_used,
            keep_fraction,
            expert_bytes,
            weigh_by_rank,
            out,
        } => {
            let report = twarok::expert_pruning::run(
                &trace,
                &out,
                &twarok::expert_pruning::Options {
                    expert_count: experts,
                    expert_used,
                    keep_fraction,
                    expert_bytes,
                    weigh_by_rank,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Bench {
            direct,
            gateway,
            model,
            runs,
            warmups,
            max_tokens,
            workload,
            min_completion_tokens,
            generation_seconds,
            streaming,
            reasoning_strength,
            require_correctness,
            require_min_tokens,
            execute,
        } => {
            anyhow::ensure!(
                execute,
                "bench sends real inference requests; provide --execute explicitly"
            );
            let receipt = twarok::acceptance::bench(twarok::acceptance::BenchOptions {
                direct,
                gateway,
                model,
                runs,
                warmups,
                max_tokens,
                streaming,
                generation_seconds,
                reasoning_strength,
                workload,
                min_completion_tokens,
            })
            .await?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            if require_correctness {
                twarok::acceptance::enforce_correctness(&receipt)?;
            }
            if require_min_tokens {
                twarok::acceptance::enforce_long_decode(&receipt)?;
            }
        }
        Command::Smoke {
            server,
            model,
            model_id,
            backend: kind,
            gpu_layers,
            device,
            context_size,
            max_model_mib,
            startup_seconds,
            generation_seconds,
            gpu_headroom_mib,
            runs,
            workload,
            max_tokens,
            min_completion_tokens,
            streaming,
            require_gpu_evidence,
            memory_profile,
            execute,
        } => {
            anyhow::ensure!(
                execute,
                "smoke launches a real model; provide --execute explicitly"
            );
            let requested = backend(server, model, 1, context_size, gpu_layers, device, kind);
            let receipt = backend::smoke(
                requested,
                backend::SmokeOptions {
                    model_id,
                    max_model_mib,
                    startup_seconds,
                    generation_seconds,
                    gpu_headroom_mib,
                    runs,
                    workload,
                    max_tokens,
                    min_completion_tokens,
                    streaming,
                    require_gpu_evidence,
                    memory_profile,
                },
            )
            .await?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        Command::Probe { server } => {
            let report = native_backend_probe::probe_server_binary(&server).await?;
            println!("{}", serde_json::to_string_pretty(&report.to_json())?);
        }
        Command::Check {
            server,
            model,
            backend_port,
            context_size,
            gpu_layers,
            device,
            backend: kind,
            memory_profile,
            for_smoke,
        } => {
            let selected = backend(
                server,
                model,
                backend_port,
                context_size,
                gpu_layers,
                device,
                kind,
            );
            let (selected, evidence) = selected.preflight().await?;
            if memory_profile.active() || for_smoke {
                let bytes = twarok::gguf::model_total_bytes(&selected.model)?;
                let profile = memory_profile.prepare(&evidence, bytes).await?;
                let smoke_headroom = if for_smoke {
                    Some(twarok::memory_profile::MemoryProfile::smoke_headroom(
                        bytes,
                        memory_profile,
                    )?)
                } else {
                    None
                };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "native_preflight": evidence,
                        "memory_profile_preflight": profile.receipt,
                        "owned_smoke_headroom": smoke_headroom
                    }))?
                );
            } else {
                println!("{}", serde_json::to_string_pretty(&evidence)?);
            }
        }
        Command::Run {
            model,
            server,
            listen,
            backend_port,
            context_size,
            backend: kind,
            device,
            startup_seconds,
            memory_profile,
            host_ram_cap_mib,
            plan_only,
            moe_heat_file,
            moe_cache_cpu_share,
            moe_prefetch,
            moe_cache_route_j,
            moe_cache_route_m,
            spec_type,
            spec_adaptive,
            auto_tune,
            speed,
        } => {
            let server = twarok::run::locate_server(server)?;
            let mut report = native_backend_probe::probe_server_binary(&server)
                .await?
                .to_json();
            // The engine's free-VRAM figure can ignore what other processes hold;
            // the OS accounting of each card corrects it before any decision.
            let corrections = match twarok::run::os_adapters() {
                Ok(adapters) => twarok::run::reconcile_free_with_os(&mut report, &adapters),
                Err(_) => Vec::new(),
            };
            let inspected = twarok::gguf::inspect(&model)?;
            let model_bytes = twarok::gguf::model_total_bytes(&model)?;
            let mut plan =
                twarok::run::decide(&report, &inspected, model_bytes, kind, device.as_deref())?;
            for (index, line) in corrections.into_iter().enumerate() {
                plan.reasons.insert(index, line);
            }
            // The hot plan is checked against the card and the host before anything
            // loads; when it cannot fit, the tiered profile serves the model instead.
            let host_available_mib = twarok::memory::observe(200)
                .ok()
                .and_then(|m| m["physical_available_mib"].as_u64());
            twarok::run::fallback_if_hot_plan_cannot_fit(
                &mut plan,
                &report,
                &inspected,
                context_size,
                host_available_mib,
                cfg!(windows),
            );
            if let Some(profile) = memory_profile {
                // The operator knows something the headers do not (host RAM too
                // small for the hot plan, an SSD worth paging from): honour it.
                plan.profile = profile;
                plan.gpu_layers = if profile.native_auto_fit() { 0 } else { 99 };
                plan.reasons.push(format!(
                    "profile: {} (requested with --memory-profile; overrides the automatic choice)",
                    profile.name()
                ));
            }
            // An explicit cap overrides the automatic one from the plan; 0 turns it off.
            let host_ram_cap_mib = match host_ram_cap_mib {
                Some(0) => {
                    plan.host_ram_cap_mib = None;
                    plan.reasons
                        .push("host RAM cap: off (--host-ram-cap-mib 0)".to_string());
                    None
                }
                Some(cap) => {
                    plan.host_ram_cap_mib = None;
                    Some(cap)
                }
                None => plan.host_ram_cap_mib,
            };
            if let Some(cap) = host_ram_cap_mib.filter(|_| plan.host_ram_cap_mib.is_none()) {
                let cap = twarok::memory_profile::host_ram_cap_mib(cap)?;
                plan.reasons.push(if cfg!(windows) {
                    format!("host RAM cap: {cap} MiB working set on the engine (Job Object); pages above it page back in from the model file")
                } else {
                    format!("host RAM cap: {cap} MiB requested but not enforced on this OS (Windows Job Object only)")
                });
            }
            let fs_info = twarok::hardware_calibration::detect_mount_fs(&model);
            let free_vram = plan
                .device
                .as_deref()
                .and_then(|id| {
                    report["devices"].as_array().and_then(|arr| {
                        arr.iter()
                            .find(|d| d["id"].as_str() == Some(id))
                            .and_then(|d| d["free_mb"].as_u64())
                    })
                })
                .unwrap_or(0);
            let fit = twarok::hardware_calibration::estimate_fit(
                &inspected,
                free_vram,
                host_available_mib.unwrap_or(0),
                context_size,
                fs_info.as_ref(),
            );
            plan.reasons.push(format!(
                "fit estimate: {} ({:.1}% in VRAM+Tier-2 RAM, ~{:.0} MB/tok SSD spill; {})",
                fit.regime,
                fit.estimated_resident_pct,
                fit.estimated_ssd_miss_mb_per_token,
                fit.guidance
            ));

            let caps = &report["capabilities"];
            let has_nextn = inspected["metadata"].as_object().is_some_and(|m| {
                m.iter().any(|(k, v)| {
                    k.ends_with(".nextn_predict_layers") && v.as_u64().unwrap_or(0) > 0
                })
            });
            let effective_spec_type = spec_type.or_else(|| {
                (auto_tune && caps["spec_type"] == true)
                    .then(|| twarok::serving::auto_spec_type(has_nextn).to_string())
            });
            if auto_tune && has_nextn && effective_spec_type.as_deref() == Some("ngram-mod") {
                plan.reasons.push(
                    "draft model: MTP head left off (measured slower on this class of card); pass --spec-type draft-mtp to force it".to_string(),
                );
            }
            let effective_spec_adaptive =
                spec_adaptive || (auto_tune && caps["spec_adaptive"] == true);
            let effective_prefetch = moe_prefetch;
            let effective_route = twarok::serving::resolve_cache_route(
                moe_cache_route_j,
                moe_cache_route_m,
                speed,
                false,
            );
            if let Some((j, m)) = effective_route {
                let window = if m > 0 {
                    format!("the top {m}")
                } else {
                    "the engine's default window".to_string()
                };
                plan.reasons.push(format!(
                    "expert routing: cache-aware (top {j} choices exact, the rest from loaded experts within {window}); answers can differ from exact routing (1 of 40 test answers changed on a 122B, none on a 94 GB model); --speed exact turns it off"
                ));
                if std::env::var_os(twarok::serving::ROUTE_BATCH_ENV).is_none() {
                    plan.reasons.push(format!(
                        "prompt routing: batches of up to {} prompt tokens are routed the same way (first token 16.9 s to 10.1 s on a 71 GB model); set {}=8 to keep prompts exact",
                        twarok::serving::ROUTE_BATCH_TOKENS,
                        twarok::serving::ROUTE_BATCH_ENV
                    ));
                }
            } else if speed == Some(twarok::serving::SpeedMode::Exact) {
                plan.reasons
                    .push("expert routing: exact (the model's own choices)".to_string());
            }
            if auto_tune {
                plan.reasons.push(format!(
                    "auto-tune: spec={:?} adaptive={} prefetch={:?} cache_route={:?}",
                    effective_spec_type,
                    effective_spec_adaptive,
                    effective_prefetch,
                    effective_route
                ));
            }
            print!(
                "{}",
                twarok::run::describe(&plan, &server, &model, context_size)
            );
            if plan_only {
                return Ok(());
            }
            let selected = backend(
                server,
                model,
                backend_port,
                context_size,
                plan.gpu_layers,
                plan.device.clone(),
                plan.backend,
            );
            let serving = ServingOptions {
                cache_disk: None,
                cache_disk_limit_gib: None,
                sleep_idle_seconds: None,
                spec_adaptive: effective_spec_adaptive,
                spec_type: effective_spec_type,
                decision_seqs: None,
                cache_reuse: None,
                host_ram_cap_mib,
                moe_heat_file,
                moe_cache_cpu_share,
                moe_prefetch: effective_prefetch,
                moe_cache_route: effective_route,
            };
            backend::managed(listen, selected, startup_seconds, plan.profile, serving).await?;
        }
        Command::Managed {
            server,
            model,
            listen,
            backend_port,
            context_size,
            gpu_layers,
            device,
            backend: kind,
            startup_seconds,
            memory_profile,
            cache_disk,
            cache_disk_limit_gib,
            sleep_idle_seconds,
            spec_adaptive,
            spec_type,
            decision_seqs,
            cache_reuse,
            moe_heat_file,
            moe_cache_cpu_share,
            moe_prefetch,
            moe_cache_route_j,
            moe_cache_route_m,
        } => {
            let selected = backend(
                server,
                model,
                backend_port,
                context_size,
                gpu_layers,
                device,
                kind,
            );
            let serving = ServingOptions {
                cache_disk,
                cache_disk_limit_gib,
                sleep_idle_seconds,
                spec_adaptive,
                spec_type,
                decision_seqs,
                cache_reuse,
                host_ram_cap_mib: None,
                moe_heat_file,
                moe_cache_cpu_share,
                moe_prefetch,
                moe_cache_route: moe_cache_route_j
                    .filter(|&j| j > 0)
                    .map(|j| (j, moe_cache_route_m.unwrap_or(0))),
            };
            backend::managed(listen, selected, startup_seconds, memory_profile, serving).await?;
        }
    }
    Ok(())
}

/// Resolve `LAYER:EXPERT` selectors to the up, gate and down byte ranges of
/// each expert from the GGUF headers. Nothing is read here.
fn expert_spans(model: &Path, selectors: &[String]) -> Result<Vec<twarok::expert_io::ReadSpan>> {
    let index = gguf::expert_index(model)?;
    let mut spans = Vec::with_capacity(selectors.len() * 3);
    for selector in selectors {
        let (layer, expert) = selector
            .split_once(':')
            .and_then(|(l, e)| Some((l.parse::<u64>().ok()?, e.parse::<u64>().ok()?)))
            .ok_or_else(|| anyhow::anyhow!("--expert takes LAYER:EXPERT, got {selector:?}"))?;
        for kind in gguf::ExpertKind::ALL {
            if index.tensor(layer, kind).is_none() {
                continue;
            }
            let range = index.expert_range(layer, kind, expert)?;
            spans.push(twarok::expert_io::ReadSpan {
                offset: range.offset,
                bytes: range.bytes,
            });
        }
    }
    anyhow::ensure!(
        !spans.is_empty(),
        "no routed-expert tensors matched the selectors"
    );
    Ok(spans)
}
