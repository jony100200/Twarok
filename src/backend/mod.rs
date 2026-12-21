use crate::{
    acceptance::{self, BenchOptions},
    config::Config,
    gguf,
    memory_profile::MemoryProfile,
    native_backend_probe::{self, BackendKind},
    proxy,
    serving::ServingOptions,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::json;
use serde_json::Value;
use std::{
    ffi::OsString,
    fs,
    net::{Ipv4Addr, SocketAddr, SocketAddrV4},
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    net::TcpListener,
    process::{Child, Command},
    time::sleep,
};

// Native backend output may contain private file paths and model metadata.
// Retain only the whitelisted offload counters, never the raw output.

mod expert_sweep;
mod managed;
mod native_log;
mod process;
mod smoke;
mod watchdog;

pub use expert_sweep::expert_sweep;
pub use managed::managed;
pub use smoke::{smoke, SmokeOptions};

#[allow(unused_imports)]
use managed::*;
#[allow(unused_imports)]
use native_log::*;
#[allow(unused_imports)]
use process::*;
#[allow(unused_imports)]
use smoke::*;
#[allow(unused_imports)]
use watchdog::*;

#[derive(Debug, Clone)]
pub struct Backend {
    pub server: PathBuf,
    pub model: PathBuf,
    pub port: u16,
    pub context_size: u32,
    pub gpu_layers: u32,
    pub device: Option<String>,
    pub kind: BackendKind,
}

impl Backend {
    pub fn validate(&self) -> Result<Value> {
        let report = gguf::inspect(&self.prepare()?.model)?;
        ensure!(
            report["trellis"].is_null(),
            "trellis GGUF is inspection-only; native runtime support is not qualified"
        );
        Ok(report)
    }

    /// Verify the executable's native flags and selected GPU without loading weights.
    pub async fn preflight(&self) -> Result<(Backend, Value)> {
        let mut ready = self.prepare()?;
        let model = gguf::inspect(&ready.model)?;
        ensure!(
            model["trellis"].is_null(),
            "trellis GGUF is inspection-only; native runtime support is not qualified"
        );
        let mut report = native_backend_probe::probe_server_binary(&ready.server).await?;
        // The engine's free figure can ignore what other processes hold; the OS
        // accounting of each card corrects it before the device is selected and
        // before the memory gate reads it (same figure `doctor` and `run` use).
        let mut backend_json = report.to_json();
        if let Ok(adapters) = crate::run::os_adapters() {
            crate::run::reconcile_free_with_os(&mut backend_json, &adapters);
            for device in &mut report.devices {
                let corrected = backend_json["devices"]
                    .as_array()
                    .and_then(|list| {
                        list.iter()
                            .find(|d| d["id"].as_str() == Some(device.id.as_str()))
                    })
                    .and_then(|d| d["free_mb"].as_u64());
                if let Some(free) = corrected {
                    device.free_mb = free;
                }
            }
        }
        let selected =
            report.select_device(ready.kind, ready.device.as_deref(), ready.gpu_layers)?;
        ready.device = selected;
        let evidence = json!({
            "schema": "twarok.launch_preflight.v1",
            "model": model,
            "backend": backend_json,
            "selected_device": ready.device,
            "gpu_layers": ready.gpu_layers,
            "context_size": ready.context_size,
            "note": "No model inference was performed."
        });
        Ok((ready, evidence))
    }

    fn prepare(&self) -> Result<Backend> {
        self.validate_options()?;
        let mut ready = self.clone();
        ready.server = resolve_existing_file(&self.server, "server")?;
        ready.model = resolve_existing_file(&self.model, "model")?;
        Ok(ready)
    }

    fn validate_options(&self) -> Result<()> {
        ensure!(self.port > 0, "backend port must be non-zero");
        ensure!(
            (256..=1_048_576).contains(&self.context_size),
            "invalid context size"
        );
        ensure!(self.gpu_layers <= 100_000, "invalid GPU layer count");
        if let Some(device) = &self.device {
            ensure!(
                !device.is_empty()
                    && device.len() <= 64
                    && device
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || "-_:.".contains(c)),
                "invalid device name"
            );
        }
        Ok(())
    }

    pub fn arguments(&self) -> Result<Vec<OsString>> {
        self.validate_options()?;
        let mut args = vec![
            OsString::from("--model"),
            self.model.as_os_str().to_owned(),
            OsString::from("--host"),
            OsString::from("127.0.0.1"),
            OsString::from("--port"),
            OsString::from(self.port.to_string()),
            OsString::from("--ctx-size"),
            OsString::from(self.context_size.to_string()),
            OsString::from("--n-gpu-layers"),
            OsString::from(self.gpu_layers.to_string()),
            // Prometheus counters on the engine's /metrics, including the KS
            // expert-cache hit/miss counters; read-only, loopback only.
            OsString::from("--metrics"),
        ];
        if let Some(device) = &self.device {
            args.extend([OsString::from("--device"), OsString::from(device)]);
        }
        Ok(args)
    }

    /// Tiered native --fit must get an UNSET layer count. Passing an explicit
    /// --n-gpu-layers=0 or 99 can prevent native automatic placement.
    pub fn arguments_for_profile(&self, profile: MemoryProfile) -> Result<Vec<OsString>> {
        let mut args = self.arguments()?;
        if profile.native_auto_fit() {
            let index = args
                .iter()
                .position(|value| value == std::ffi::OsStr::new("--n-gpu-layers"))
                .context("native GPU layer argument missing")?;
            args.drain(index..index + 2);
        }
        Ok(args)
    }
}

async fn wait_ready(child: &mut Child, port: u16, seconds: u64) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let url = format!("http://127.0.0.1:{port}/health");
    let client = proxy::client()?;
    loop {
        if let Some(status) = child.try_wait()? {
            bail!("native backend exited before becoming ready: {status}");
        }
        if let Ok(response) = client
            .get(&url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            if response.status().is_success() && owns_port(child, port).unwrap_or(false) {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            bail!("native backend did not become ready before deadline");
        }
        sleep(Duration::from_millis(300)).await;
    }
}

// This process owns only the child it created. Never discovers or kills other workers.

/// Minimum free-VRAM check from the native backend; it does not prove allocation.
fn gpu_memory_gate(
    evidence: &Value,
    selected: Option<&str>,
    model_bytes: u64,
    headroom_mib: u64,
    memory_profile: MemoryProfile,
) -> Result<Value> {
    let Some(id) = selected else {
        return Ok(json!({"required": false, "selected_device_verified": false}));
    };
    let devices = evidence["backend"]["devices"]
        .as_array()
        .context("missing native device inventory")?;
    let device = devices
        .iter()
        .find(|value| value["id"].as_str() == Some(id))
        .context("selected GPU absent from native inventory")?;
    let free = device["free_mb"]
        .as_u64()
        .context("native GPU free memory not measured")?;
    // Tiered fit and the hot-expert plan both size GPU residency themselves.
    let required = if memory_profile.native_auto_fit() || memory_profile.plans_gpu_placement() {
        headroom_mib.saturating_add(512)
    } else {
        model_bytes.saturating_add(1024 * 1024 - 1) / (1024 * 1024) + headroom_mib
    };
    ensure!(
        free >= required,
        "selected GPU reports insufficient free VRAM for requested profile and headroom"
    );
    Ok(json!({
        "required": true,
        "selected_device_verified": true,
        "free_vram_mib_at_preflight": free,
        "required_minimum_free_vram_mib": required,
        "native_auto_fit_requested": memory_profile.native_auto_fit(),
        "model_exceeds_gpu_weight_budget": model_bytes.div_ceil(1024 * 1024) > free.saturating_sub(headroom_mib),
        "note": "Native reported free VRAM at preflight. Tiered mode only requires safe GPU working headroom, not full model residency; the native engine must determine actual weight placement. Neither successful fit nor inference speed is proven."
    }))
}

fn resolve_existing_file(path: &Path, label: &str) -> Result<PathBuf> {
    let meta = fs::metadata(path).with_context(|| format!("{label} missing"))?;
    ensure!(meta.is_file(), "{label} is not a file");
    let canonical =
        fs::canonicalize(path).with_context(|| format!("{label} path is unavailable"))?;
    Ok(plain_absolute(&canonical))
}

pub(crate) fn plain_absolute(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\") {
        if let Some(unc) = rest.strip_prefix(r"UNC\") {
            return PathBuf::from(format!(r"\\{unc}"));
        }
        return PathBuf::from(rest);
    }
    path.to_path_buf()
}

fn configure_child_command(command: &mut Command) {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        command.process_group(0);
        unsafe {
            command.pre_exec(|| {
                if prctl(1, 9, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tokio::io::AsyncWriteExt;

    #[tokio::test]
    async fn moe_startup_watchdog_can_abort_while_native_readiness_is_pending() {
        let pending_model_load = std::future::pending::<Result<()>>();
        let simulated_pressure = async { anyhow::bail!("low available RAM") };
        let error = monitored_ready(pending_model_load, simulated_pressure, true)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("low available RAM"));
    }

    #[tokio::test]
    async fn baseline_startup_does_not_install_optional_moe_watchdog() {
        let ready = async { Ok(()) };
        let unused_pressure = async { anyhow::bail!("should not execute") };
        assert!(monitored_ready(ready, unused_pressure, false).await.is_ok());
    }

    #[test]
    fn owned_moe_watchdog_checks_ram_and_commit_not_pagefile_usage() {
        assert_eq!(
            critical_owned_memory(&json!({
                "os":"windows", "physical_available_mib":2048, "commit_headroom_mib":9000
            })),
            None
        );
        assert!(critical_owned_memory(&json!({
            "os":"windows", "physical_available_mib":2047, "commit_headroom_mib":9000
        }))
        .is_some());
        assert!(critical_owned_memory(&json!({
            "os":"windows", "physical_available_mib":4000, "commit_headroom_mib":3071
        }))
        .is_some());
        // 4 GiB free with healthy commit is fine now: the floor is 2 GiB.
        assert_eq!(
            critical_owned_memory(&json!({
                "os":"windows", "physical_available_mib":4095, "commit_headroom_mib":10000
            })),
            None
        );
        assert!(critical_owned_memory(&json!({
            "os":"windows", "physical_available_mib":12000
        }))
        .is_some());
        assert!(critical_owned_memory(&json!({"os":"windows"})).is_some());
        assert_eq!(
            critical_owned_memory(&json!({
                "os":"linux", "physical_available_mib":9000,
                "linux_memory_psi":{"full_avg10_percent":5.1}
            })),
            None
        );
        assert!(critical_owned_memory(&json!({
            "os":"linux", "physical_available_mib":3500,
            "linux_memory_psi":{"full_avg10_percent":5.1}
        }))
        .is_some());
        assert!(critical_owned_memory(&json!({
            "os":"linux", "physical_available_mib":9000,
            "linux_memory_psi":{"full_avg10_percent":25.1}
        }))
        .is_some());
    }

    #[test]
    fn ple_mapping_receipt_rejects_conflicting_or_invalid_reports() {
        let mut capture = NativeOffload::default();
        assert_eq!(capture.receipt()["ple_mapped_bytes_reported"], Value::Null);
        capture.observe(b"KS PLE mapped bytes = 21474836480");
        assert_eq!(
            capture.receipt()["ple_mapped_bytes_reported"],
            21474836480u64
        );
        let mut other = NativeOffload::default();
        other.observe(b"KS PLE mapped bytes = 21474836480");
        capture.merge(other);
        assert_eq!(capture.receipt()["ple_mapping_conflict"], false);
        capture.observe(b"KS PLE mapped bytes = 1");
        assert_eq!(capture.receipt()["ple_mapped_bytes_reported"], Value::Null);
        assert_eq!(capture.receipt()["ple_mapping_conflict"], true);
        let mut invalid = NativeOffload::default();
        invalid.observe(b"KS PLE mapped bytes = 0");
        assert_eq!(invalid.receipt()["ple_mapping_conflict"], true);
    }

    #[test]
    fn parses_only_valid_native_layer_offload_counters() {
        let mut proof = NativeOffload::default();
        proof.observe(b"llama_model_load_tensors: offloaded 34/34 layers to GPU");
        assert_eq!(proof.layers, Some(34));
        assert_eq!(proof.total_layers, Some(34));
        proof.observe(b"offloaded 99/34 layers to GPU");
        proof.observe(b"offloaded 34/34 layers to CPU");
        proof.observe(b"offloaded secret/34 layers to GPU");
        assert_eq!(proof.layers, Some(34));
        assert_eq!(proof.receipt()["positive_gpu_offload_reported"], true);
        let receipt = proof.receipt().to_string();
        assert!(!receipt.contains("llama_model_load_tensors"));
        assert!(!receipt.contains("secret"));

        let mut empty = NativeOffload::default();
        empty.observe(b"offloaded 0/34 layers to GPU");
        assert_eq!(empty.receipt()["positive_gpu_offload_reported"], false);
        empty.merge(proof);
        assert_eq!(empty.layers, Some(34));
    }

    #[test]
    fn parses_native_moe_cache_allocation_without_leaking_log_text() {
        let mut capture = NativeOffload::default();
        capture.observe(b"llama_moe_cache::impl: Vulkan0 MoE cache size =  512.00 MiB for 4096.00 MiB of host experts");
        capture.observe(b"llama_moe_cache::impl: Vulkan1 MoE cache size =  256.50 MiB for 2048.00 MiB of host experts");
        capture.observe(b"MoE cache size = NaN MiB");
        capture.observe(b"MoE cache size = -12 MiB");
        capture.observe(b"private file name: /untrusted/model.gguf");
        let receipt = capture.receipt();
        assert_eq!(receipt["positive_moe_cache_allocation_reported"], true);
        assert_eq!(receipt["moe_cache_allocated_mib"], 768.5);
        assert!(!receipt.to_string().contains("model.gguf"));
        let mut other = NativeOffload::default();
        other.observe(b"MoE cache size = 1.25 MiB");
        capture.merge(other);
        assert_eq!(capture.receipt()["moe_cache_allocated_mib"], 769.75);
    }

    #[test]
    fn native_moe_cache_traffic_is_numeric_and_private_logs_are_discarded() {
        let mut capture = NativeOffload::default();
        capture.observe(b"llama_moe_cache: ubatch <= 8: hits = 18, misses = 2, hit rate = 90.00%, uploaded = 3.25 MiB");
        capture.observe(b"llama_moe_cache: ubatch  > 8: hits = 1, misses = 9, hit rate = 10.00%, uploaded = 19.50 MiB");
        capture.observe(
            b"llama_moe_cache: ubatch <= 8: hits = private, misses = 2, uploaded = 99 MiB",
        );
        capture.observe(b"private model file C:/secret/weights.gguf");
        let stats = capture.receipt();
        assert_eq!(stats["moe_cache_traffic"]["hits"], 19);
        assert_eq!(stats["moe_cache_traffic"]["misses"], 11);
        assert_eq!(stats["moe_cache_traffic"]["uploaded_mib"], 22.75);
        assert_eq!(
            stats["moe_cache_traffic"]["hit_rate_percent"],
            100.0 * 19.0 / 30.0
        );
        assert!(!stats.to_string().contains("weights.gguf"));
        assert!(!stats.to_string().contains("private"));
        let mut later = NativeOffload::default();
        later.observe(b"llama_moe_cache: ubatch <= 8: hits = 2, misses = 0, hit rate = 100.00%, uploaded = 0.0 MiB");
        capture.merge(later);
        assert_eq!(capture.receipt()["moe_cache_traffic"]["hits"], 21);
    }

    #[test]
    fn native_startup_classification_cannot_expose_a_model_path() {
        let mut data = NativeOffload::default();
        data.observe(b"ggml: failed to allocate device buffer for C:/private/large.gguf");
        assert_eq!(data.receipt()["native_failure_class"], "allocation_failure");
        assert!(!data.receipt().to_string().contains("large.gguf"));
        let mut another = NativeOffload::default();
        another.observe(b"model: C:/private/large.gguf");
        assert_eq!(another.receipt()["native_failure_class"], Value::Null);
        another.observe(b"llama-server: unknown argument --hypothetical");
        assert_eq!(
            another.receipt()["native_failure_class"],
            "unsupported_native_argument"
        );
    }

    #[tokio::test]
    async fn native_log_collector_handles_fragments_and_discards_private_lines() {
        let (mut writer, reader) = tokio::io::duplex(64);
        let capture = tokio::spawn(capture_native_output(reader));
        writer
            .write_all(b"private model path: Z:/secret.gguf\n")
            .await
            .unwrap();
        writer
            .write_all(b"llama_model_load_tensors: offloaded 33/")
            .await
            .unwrap();
        writer.write_all(b"34 layers to GPU\n").await.unwrap();
        writer.write_all(&vec![b'X'; 10_000]).await.unwrap();
        writer
            .write_all(b"\noffloaded 34/34 layers to GPU\n")
            .await
            .unwrap();
        drop(writer);
        let report = capture.await.unwrap().unwrap().receipt();
        assert_eq!(report["offloaded_layers"], 34);
        assert_eq!(report["total_layers"], 34);
        assert_eq!(report["positive_gpu_offload_reported"], true);
        assert!(!report.to_string().contains("secret.gguf"));
    }

    #[test]
    fn smoke_supplies_explicit_alias_without_changing_managed_backend() -> Result<()> {
        let selected = backend();
        let managed = selected.arguments()?;
        assert!(!managed.iter().any(|arg| arg.to_string_lossy() == "--alias"));
        let smoke = smoke_arguments(&selected, "owned-test-model", MemoryProfile::Standard)?;
        assert!(smoke.windows(2).any(|pair| {
            pair[0].to_string_lossy() == "--reasoning" && pair[1].to_string_lossy() == "off"
        }));
        assert!(smoke.windows(2).any(|pair| {
            pair[0].to_string_lossy() == "--reasoning-budget" && pair[1].to_string_lossy() == "0"
        }));
        assert!(smoke.windows(2).any(|pair| {
            pair[0].to_string_lossy() == "--alias"
                && pair[1].to_string_lossy() == "owned-test-model"
        }));
        Ok(())
    }

    fn backend() -> Backend {
        Backend {
            server: PathBuf::from("llama-server"),
            model: PathBuf::from("example.gguf"),
            port: 8099,
            context_size: 4096,
            gpu_layers: 0,
            device: None,
            kind: BackendKind::Auto,
        }
    }

    #[tokio::test]
    async fn smoke_refuses_invalid_limits_before_spawning_anything() {
        for (mib, seconds, runs) in [
            (0, 30, 1),
            (4097, 30, 1),
            (1, 4, 1),
            (1, 601, 1),
            (1, 30, 0),
            (1, 30, 6),
        ] {
            let result = smoke(
                backend(),
                SmokeOptions {
                    model_id: "test-model".into(),
                    max_model_mib: mib,
                    startup_seconds: seconds,
                    generation_seconds: 30,
                    gpu_headroom_mib: 1024,
                    runs,
                    streaming: false,
                    require_gpu_evidence: false,
                    memory_profile: MemoryProfile::Standard,
                    workload: acceptance::BenchWorkload::Arithmetic,
                    max_tokens: 64,
                    min_completion_tokens: 128,
                },
            )
            .await;
            assert!(result.is_err());
        }
        assert!(smoke(
            backend(),
            SmokeOptions {
                model_id: "".into(),
                max_model_mib: 128,
                startup_seconds: 30,
                generation_seconds: 30,
                gpu_headroom_mib: 1024,
                runs: 1,
                streaming: false,
                require_gpu_evidence: false,
                memory_profile: MemoryProfile::Standard,
                workload: acceptance::BenchWorkload::Arithmetic,
                max_tokens: 64,
                min_completion_tokens: 128,
            }
        )
        .await
        .is_err());
    }

    #[tokio::test]
    async fn long_decode_smoke_rejects_invalid_budget_without_loading_a_model() {
        let mut options = SmokeOptions {
            model_id: "test-model".into(),
            max_model_mib: 4096,
            startup_seconds: 30,
            generation_seconds: 90,
            gpu_headroom_mib: 1024,
            runs: 2,
            streaming: false,
            require_gpu_evidence: false,
            memory_profile: MemoryProfile::Standard,
            workload: acceptance::BenchWorkload::LongDecode,
            max_tokens: 512,
            min_completion_tokens: 128,
        };
        let error = smoke(backend(), options.clone()).await.unwrap_err();
        assert!(error.to_string().contains("requires streaming"));
        options.streaming = true;
        options.max_tokens = 64;
        let error = smoke(backend(), options.clone()).await.unwrap_err();
        assert!(error.to_string().contains("min_completion_tokens"));
        options.max_tokens = 512;
        options.min_completion_tokens = 10;
        let error = smoke(backend(), options).await.unwrap_err();
        assert!(error.to_string().contains("min_completion_tokens"));
    }

    #[test]
    fn gpu_headroom_rejects_unverified_capacity() {
        let evidence = json!({"backend":{"devices":[{"id":"SYCL0","free_mb":1400}]}});
        let model = 800 * 1024 * 1024;
        assert!(gpu_memory_gate(
            &evidence,
            Some("SYCL0"),
            model,
            1024,
            MemoryProfile::Standard
        )
        .is_err());
        assert!(gpu_memory_gate(
            &evidence,
            Some("SYCL1"),
            model,
            256,
            MemoryProfile::Standard
        )
        .is_err());
        assert!(gpu_memory_gate(
            &evidence,
            Some("SYCL0"),
            model,
            256,
            MemoryProfile::Standard
        )
        .is_ok());
        assert_eq!(
            gpu_memory_gate(&evidence, None, model, 1024, MemoryProfile::Standard).unwrap()
                ["required"],
            false
        );
    }

    #[test]
    fn native_tiered_fit_unsets_gpu_layer_count_without_changing_standard_argv() {
        let mut selected = backend();
        selected.gpu_layers = 0;
        selected.device = Some("Vulkan2".into());
        let standard = selected
            .arguments_for_profile(MemoryProfile::Standard)
            .unwrap();
        assert!(standard
            .windows(2)
            .any(|pair| pair[0] == "--n-gpu-layers" && pair[1] == "0"));
        let tiered = selected
            .arguments_for_profile(MemoryProfile::SsdVramTiered)
            .unwrap();
        assert!(!tiered.iter().any(|arg| arg == "--n-gpu-layers"));
        assert!(tiered
            .windows(2)
            .any(|pair| pair[0] == "--device" && pair[1] == "Vulkan2"));
        assert_eq!(standard.len(), tiered.len() + 2);
        let smoke = smoke_arguments(&selected, "owned-test", MemoryProfile::SsdVramTiered).unwrap();
        assert!(smoke.iter().any(|arg| arg == "--alias"));
        assert!(!smoke.iter().any(|arg| arg == "--n-gpu-layers"));
    }

    #[test]
    fn oversized_model_may_enter_tiered_gpu_headroom_gate_but_not_standard_gate() {
        let model_bytes = 42 * 1024 * 1024 * 1024_u64;
        let evidence = json!({"backend":{"devices":[{"id":"Vulkan2","free_mb":18000}]}});
        assert!(gpu_memory_gate(
            &evidence,
            Some("Vulkan2"),
            model_bytes,
            1024,
            MemoryProfile::Standard
        )
        .is_err());
        let report = gpu_memory_gate(
            &evidence,
            Some("Vulkan2"),
            model_bytes,
            1024,
            MemoryProfile::SsdVramTiered,
        )
        .unwrap();
        assert_eq!(report["native_auto_fit_requested"], true);
        assert_eq!(report["model_exceeds_gpu_weight_budget"], true);
        assert_eq!(report["required_minimum_free_vram_mib"], 1536);
        let low = json!({"backend":{"devices":[{"id":"Vulkan2","free_mb":1500}]}});
        assert!(gpu_memory_gate(
            &low,
            Some("Vulkan2"),
            model_bytes,
            1024,
            MemoryProfile::SsdVramTiered
        )
        .is_err());
    }

    #[test]
    fn reads_linux_peak_rss_only_when_reported() {
        assert_eq!(
            parse_linux_peak_rss("Name:\tllama\nVmHWM:\t123456 kB\nVmRSS:\t50 kB\n"),
            Some(123456)
        );
        assert_eq!(parse_linux_peak_rss("VmRSS:\t100 kB"), None);
    }

    #[test]
    fn builds_explicit_local_argv_without_shells() {
        let args = backend().arguments().unwrap();
        assert_eq!(args[0], "--model");
        assert_eq!(args[1], Path::new("example.gguf").as_os_str());
        assert_eq!(args[3], "127.0.0.1");
        assert_eq!(args[5], "8099");
        assert!(!args.iter().any(|arg| arg == "--rpc"));
    }

    #[test]
    fn rejects_unbounded_options() {
        let mut value = backend();
        value.port = 0;
        assert!(value.arguments().is_err());
        value.port = 8099;
        value.context_size = 0;
        assert!(value.arguments().is_err());
        value.context_size = 4096;
        value.device = Some("SYCL0;shutdown".into());
        assert!(value.arguments().is_err());
    }

    #[test]
    fn resolves_files_without_a_verbatim_prefix() {
        let dir = std::env::temp_dir().join(format!("twarok-path-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("model.gguf");
        fs::write(&file, b"gguf").unwrap();
        let mut value = backend();
        value.server = file.clone();
        value.model = file;
        let ready = value.prepare().unwrap();
        let server = ready.server.to_string_lossy();
        assert!(ready.server.is_absolute());
        assert!(!server.starts_with(r"\\?\"));
        let mut directory = backend();
        directory.server = dir.clone();
        assert!(directory.prepare().is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recognizes_this_process_as_the_loopback_listener() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        assert_eq!(port_owner(port).unwrap(), Some(std::process::id()));
    }

    #[cfg(windows)]
    #[test]
    fn closing_the_job_stops_the_child() {
        use std::os::windows::io::AsRawHandle;
        let mut child = std::process::Command::new("ping")
            .args(["-n", "8", "127.0.0.1"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let guard = contain_raw(child.as_raw_handle(), None).unwrap();
        if !guard.armed() {
            drop(guard);
            let _ = child.kill();
            let _ = child.wait();
            return;
        }
        // Job-close termination reports exit code 0. The child must still be
        // running while the job handle is open, then stop when it closes.
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(child.try_wait().unwrap().is_none());
        drop(guard);
        let started = std::time::Instant::now();
        let status = child.wait().unwrap();
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "job close left the child running: {status}"
        );
    }

    #[cfg(windows)]
    fn spawn_memory_toucher() -> std::process::Child {
        std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "$a = New-Object byte[] (300MB); for ($i = 0; $i -lt $a.Length; $i += 4096) { $a[$i] = 1 }; Start-Sleep -Seconds 8",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    }

    #[cfg(windows)]
    fn working_set_mib(child: &std::process::Child) -> u64 {
        use std::os::windows::io::AsRawHandle;
        let mut info = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        let ok = unsafe {
            GetProcessMemoryInfo(
                child.as_raw_handle(),
                &mut info,
                std::mem::size_of::<ProcessMemoryCounters>() as u32,
            )
        };
        assert_ne!(ok, 0, "GetProcessMemoryInfo failed");
        (info.working_set_size / (1024 * 1024)) as u64
    }

    #[cfg(windows)]
    #[test]
    fn working_set_cap_bounds_a_child_that_touches_more() {
        use std::os::windows::io::AsRawHandle;
        let settle = std::time::Duration::from_secs(4);

        let mut capped = spawn_memory_toucher();
        let guard = contain_raw(capped.as_raw_handle(), Some(64)).unwrap();
        if !guard.armed() {
            drop(guard);
            let _ = capped.kill();
            let _ = capped.wait();
            return;
        }
        std::thread::sleep(settle);
        let capped_ws = working_set_mib(&capped);
        let _ = capped.kill();
        let _ = capped.wait();
        drop(guard);

        let mut free = spawn_memory_toucher();
        std::thread::sleep(settle);
        let free_ws = working_set_mib(&free);
        let _ = free.kill();
        let _ = free.wait();

        assert!(
            free_ws > 200,
            "negative control touched too little to prove anything: {free_ws} MiB"
        );
        assert!(
            capped_ws <= 80,
            "working-set cap of 64 MiB not enforced: {capped_ws} MiB resident (uncapped twin {free_ws} MiB)"
        );
    }
}
