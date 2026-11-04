use crate::{
    acceptance::{self, BenchOptions},
    config::Config,
    gguf,
    memory_profile::MemoryProfile,
    probe::{self, BackendKind},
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
#[derive(Default)]
struct NativeOffload {
    layers: Option<u32>,
    total_layers: Option<u32>,
    moe_cache_allocated_mib: Option<f64>,
    moe_small: Option<MoeTraffic>,
    moe_large: Option<MoeTraffic>,
    native_failure_class: Option<&'static str>,
}

#[derive(Clone, Copy, Default)]
struct MoeTraffic {
    hits: u64,
    misses: u64,
    uploaded_mib: f64,
}

impl MoeTraffic {
    fn merge(self, other: Self) -> Self {
        Self {
            hits: self.hits.saturating_add(other.hits),
            misses: self.misses.saturating_add(other.misses),
            uploaded_mib: self.uploaded_mib + other.uploaded_mib,
        }
    }
}

fn parse_moe_traffic(text: &str) -> Option<(bool, MoeTraffic)> {
    if !text.contains("llama_moe_cache:") {
        return None;
    }
    let small = if text.contains("ubatch <= 8:") {
        true
    } else if text.contains("ubatch  > 8:") {
        false
    } else {
        return None;
    };
    let hits = text
        .split("hits = ")
        .nth(1)?
        .split(',')
        .next()?
        .trim()
        .parse()
        .ok()?;
    let misses = text
        .split("misses = ")
        .nth(1)?
        .split(',')
        .next()?
        .trim()
        .parse()
        .ok()?;
    let uploaded_mib: f64 = text
        .split("uploaded = ")
        .nth(1)?
        .split(" MiB")
        .next()?
        .trim()
        .parse()
        .ok()?;
    if !uploaded_mib.is_finite() || uploaded_mib < 0.0 {
        return None;
    }
    Some((
        small,
        MoeTraffic {
            hits,
            misses,
            uploaded_mib,
        },
    ))
}

fn native_failure_class(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    if lower.contains("out of memory") || lower.contains("failed to allocate") {
        Some("allocation_failure")
    } else if lower.contains("unrecognized argument") || lower.contains("unknown argument") {
        Some("unsupported_native_argument")
    } else if lower.contains("moe cache") && (lower.contains("failed") || lower.contains("error")) {
        Some("moe_cache_initialization")
    } else if lower.contains("failed to load model") || lower.contains("error loading model") {
        Some("model_load_failure")
    } else if lower.contains("vulkan") && lower.contains("error") {
        Some("vulkan_backend_failure")
    } else if lower.contains("unsupported model") {
        Some("unsupported_model")
    } else {
        None
    }
}

fn critical_owned_memory(reading: &Value) -> Option<&'static str> {
    let Some(ram) = reading["physical_available_mib"].as_u64() else {
        return Some("physical RAM availability cannot be measured");
    };
    // Owner decision 2026-11-04: a 2 GiB floor keeps the desktop responsive;
    // everything above it belongs to the models. The commit floor below is
    // what prevents a crash. Same figure as memory_profile::RAM_RESERVE_MIB.
    if ram < crate::memory_profile::ram_floor_mib() {
        return Some(
            "physical RAM fell below the owned-process floor (2 GiB unless TWAROK_RAM_FLOOR_MIB)",
        );
    }
    if reading["os"] == "windows" {
        let Some(headroom) = reading["commit_headroom_mib"].as_u64() else {
            return Some("Windows commit headroom cannot be measured");
        };
        if headroom < 3072 {
            return Some("Windows commit headroom fell below the 3 GiB safety floor");
        }
    } else if reading["os"] == "linux"
        && reading["linux_memory_psi"]["full_avg10_percent"]
            .as_f64()
            .is_some_and(|pct| pct >= 5.0)
    {
        return Some("Linux memory PSI full stalls exceeded 5%");
    }
    None
}

// Monitor only a newly spawned, explicitly owned MoE-cache smoke process.
// Returning an error triggers the existing child cleanup path. Other model
// processes are never searched for, adopted, stopped or reconfigured.
async fn watch_owned_moe_memory() -> Result<()> {
    loop {
        sleep(Duration::from_secs(1)).await;
        let reading = tokio::task::spawn_blocking(|| crate::memory::observe(200)).await??;
        if let Some(reason) = critical_owned_memory(&reading) {
            bail!("stopping owned MoE native process: {reason}");
        }
    }
}

// The watchdog must cover native model STARTUP as well as generation. Model
// loading can rapidly fault many SSD-backed pages into physical RAM.
async fn monitored_ready<F, G>(ready: F, watchdog: G, enabled: bool) -> Result<()>
where
    F: std::future::Future<Output = Result<()>>,
    G: std::future::Future<Output = Result<()>>,
{
    if enabled {
        tokio::select! {
            result = ready => result,
            pressure = watchdog => pressure,
        }
    } else {
        ready.await
    }
}

impl NativeOffload {
    fn observe(&mut self, line: &[u8]) {
        let Ok(text) = std::str::from_utf8(line) else {
            return;
        };
        if self.native_failure_class.is_none() {
            self.native_failure_class = native_failure_class(text);
        }
        if let Some((small, stats)) = parse_moe_traffic(text) {
            let slot = if small {
                &mut self.moe_small
            } else {
                &mut self.moe_large
            };
            *slot = Some(slot.map_or(stats, |previous| previous.merge(stats)));
        }
        // Native cache startup emits only numeric totals and backend buffer
        // names. Retain the number, never arbitrary log lines or model paths.
        if let Some(rest) = text.split("MoE cache size = ").nth(1) {
            if let Some(value) = rest
                .split(" MiB")
                .next()
                .and_then(|n| n.trim().parse::<f64>().ok())
            {
                if value.is_finite() && (0.0..=65536.0).contains(&value) {
                    self.moe_cache_allocated_mib =
                        Some(self.moe_cache_allocated_mib.unwrap_or(0.0) + value);
                }
            }
        }
        let Some(rest) = text.split("offloaded ").nth(1) else {
            return;
        };
        let Some(numbers) = rest.split(" layers to GPU").next() else {
            return;
        };
        if !rest.contains(" layers to GPU") {
            return;
        }
        let Some((layers, total)) = numbers.split_once('/') else {
            return;
        };
        let (Ok(layers), Ok(total)) = (layers.parse::<u32>(), total.parse::<u32>()) else {
            return;
        };
        if total == 0 || layers > total {
            return;
        }
        if self.layers.is_none_or(|current| layers > current) {
            self.layers = Some(layers);
            self.total_layers = Some(total);
        }
    }

    fn merge(&mut self, other: Self) {
        if self.native_failure_class.is_none() {
            self.native_failure_class = other.native_failure_class;
        }
        self.moe_small = match (self.moe_small, other.moe_small) {
            (Some(a), Some(b)) => Some(a.merge(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        self.moe_large = match (self.moe_large, other.moe_large) {
            (Some(a), Some(b)) => Some(a.merge(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        self.moe_cache_allocated_mib =
            match (self.moe_cache_allocated_mib, other.moe_cache_allocated_mib) {
                (Some(a), Some(b)) => Some(a + b),
                (Some(v), None) | (None, Some(v)) => Some(v),
                (None, None) => None,
            };
        if self
            .layers
            .is_none_or(|count| other.layers.is_some_and(|n| n > count))
        {
            self.layers = other.layers;
            self.total_layers = other.total_layers;
        }
    }

    fn receipt(&self) -> Value {
        let (hits, misses, uploaded_mib) = [self.moe_small, self.moe_large]
            .into_iter()
            .flatten()
            .fold((0_u64, 0_u64, 0_f64), |(h, m, bytes), stats| {
                (
                    h.saturating_add(stats.hits),
                    m.saturating_add(stats.misses),
                    bytes + stats.uploaded_mib,
                )
            });
        let total = hits.saturating_add(misses);
        json!({
            "source": "owned_native_backend_startup_log",
            "offloaded_layers": self.layers,
            "total_layers": self.total_layers,
            "positive_gpu_offload_reported": self.layers.is_some_and(|n| n > 0),
            "moe_cache_allocated_mib": self.moe_cache_allocated_mib,
            "positive_moe_cache_allocation_reported": self.moe_cache_allocated_mib.is_some_and(|n| n > 0.0),
            "native_failure_class": self.native_failure_class,
            "moe_cache_traffic": if self.moe_small.is_some() || self.moe_large.is_some() {
                json!({
                    "hits": hits,
                    "misses": misses,
                    "hit_rate_percent": if total == 0 { None } else { Some(100.0 * hits as f64 / total as f64) },
                    "uploaded_mib": uploaded_mib,
                    "native_log_sample": "destructor_stats"
                })
            } else { Value::Null },
            "note": "Whitelisted numeric counters from an owned native process. Cache traffic is reported by native shutdown logs and is absent if none were emitted. No raw model paths, prompts, or log lines retained. These are not independent GPU timing or allocation measurements."
        })
    }
}

/// Drain every byte, including oversized/untrusted log lines, without retaining
/// arbitrary native output in memory or in acceptance receipts.
async fn capture_native_output<R: AsyncRead + Unpin>(
    mut input: R,
) -> std::io::Result<NativeOffload> {
    let mut capture = NativeOffload::default();
    let mut buffer = [0_u8; 8192];
    let mut line = Vec::with_capacity(256);
    let mut overlong = false;
    loop {
        let count = input.read(&mut buffer).await?;
        if count == 0 {
            break;
        }
        for &byte in &buffer[..count] {
            if byte == b'\n' {
                if !overlong {
                    capture.observe(&line);
                }
                line.clear();
                overlong = false;
            } else if !overlong {
                if line.len() < 4096 {
                    line.push(byte);
                } else {
                    overlong = true;
                    line.clear();
                }
            }
        }
    }
    if !overlong {
        capture.observe(&line);
    }
    Ok(capture)
}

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
        gguf::inspect(&self.prepare()?.model)
    }

    /// Verify the executable's native flags and selected GPU without loading weights.
    pub async fn preflight(&self) -> Result<(Backend, Value)> {
        let mut ready = self.prepare()?;
        let model = gguf::inspect(&ready.model)?;
        let report = probe::probe_server_binary(&ready.server).await?;
        let selected =
            report.select_device(ready.kind, ready.device.as_deref(), ready.gpu_layers)?;
        ready.device = selected;
        let evidence = json!({
            "schema": "twarok.launch_preflight.v1",
            "model": model,
            "backend": report.to_json(),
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
pub async fn managed(
    listen: SocketAddr,
    backend: Backend,
    startup_seconds: u64,
    memory_profile: MemoryProfile,
    serving: ServingOptions,
) -> Result<()> {
    ensure!(
        (5..=600).contains(&startup_seconds),
        "startup timeout must be 5..600 seconds"
    );
    serving.validate()?;
    let (backend, evidence) = backend.preflight().await?;
    let profile = memory_profile
        .prepare(&evidence, fs::metadata(&backend.model)?.len())
        .await?;
    // KS serving flags are verified against the probed --help, like the profile.
    let serving = serving.prepare(&evidence["backend"]["capabilities"])?;
    let config = Config::new(listen, &format!("http://127.0.0.1:{}", backend.port))?;

    let listener = TcpListener::bind(config.listen)
        .await
        .context("Twarok listener port unavailable")?;
    // Refuse to adopt an existing listener or another application's model service.
    let reservation = std::net::TcpListener::bind(("127.0.0.1", backend.port))
        .context("native backend port is already occupied")?;

    let mut command = Command::new(&backend.server);
    configure_child_command(&mut command);
    command
        .args(backend.arguments_for_profile(memory_profile)?)
        .args(&profile.args)
        .args(&serving.args);
    drop(reservation);
    let mut child = command
        .spawn()
        .context("failed to start native inference backend")?;
    let containment = match contain_child(&child) {
        Ok(guard) => guard,
        Err(error) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(error);
        }
    };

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
        return Err(error);
    }

    println!(
        "Twarok serving on {} with a managed local backend",
        config.listen
    );
    if !serving.receipt.is_null() {
        println!("{}", serving.receipt);
    }
    let router = proxy::router(&config)?;
    let unexpected_exit = tokio::select! {
        signal = tokio::signal::ctrl_c() => {
            signal.context("failed to receive shutdown signal")?;
            None
        }
        status = child.wait() => {
            Some(status.context("failed to wait for backend")?)
        }
        served = axum::serve(listener, router) => {
            served.context("Twarok HTTP server failed")?;
            None
        }
    };
    if let Some(status) = unexpected_exit {
        bail!("managed backend exited: {status}");
    }
    let _ = child.start_kill();
    let _ = child.wait().await;
    drop(containment);
    Ok(())
}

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

/// OS-owned process counters, excluding descendants and GPU allocations.
#[derive(Default)]
struct ChildMemoryStats {
    peak_rss_kib: Option<u64>,
    peak_commit_mib: Option<u64>,
}

fn child_memory_stats(child: &Child) -> ChildMemoryStats {
    #[cfg(windows)]
    {
        let Some(handle) = child.raw_handle() else {
            return ChildMemoryStats::default();
        };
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
                handle,
                &mut info,
                std::mem::size_of::<ProcessMemoryCounters>() as u32,
            )
        };
        if ok != 0 {
            ChildMemoryStats {
                peak_rss_kib: Some((info.peak_working_set_size / 1024) as u64),
                // PSAPI peak PagefileUsage counts process commit, not pages
                // physically written to a pagefile on disk.
                peak_commit_mib: Some((info.peak_pagefile_usage / (1024 * 1024)) as u64),
            }
        } else {
            ChildMemoryStats::default()
        }
    }
    #[cfg(target_os = "linux")]
    {
        let peak_rss_kib = child
            .id()
            .and_then(|pid| fs::read_to_string(format!("/proc/{pid}/status")).ok())
            .and_then(|status| parse_linux_peak_rss(&status));
        ChildMemoryStats {
            peak_rss_kib,
            peak_commit_mib: None,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = child;
        ChildMemoryStats::default()
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_peak_rss(status: &str) -> Option<u64> {
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?;
    let mut parts = value.split_whitespace();
    let kib = parts.next()?.parse::<u64>().ok()?;
    (parts.next() == Some("kB")).then_some(kib)
}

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
fn smoke_arguments(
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
    let model_bytes = fs::metadata(&backend.model)?.len();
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
        .args(&profile.args);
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
    let containment = match contain_child(&child) {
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
        value = acceptance::bench(options) => value,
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

fn contain_child(child: &Child) -> Result<ProcessGuard> {
    #[cfg(windows)]
    {
        let Some(handle) = child.raw_handle() else {
            return Ok(ProcessGuard {
                job: std::ptr::null_mut(),
            });
        };
        contain_raw(handle)
    }
    #[cfg(not(windows))]
    {
        let _ = child;
        Ok(ProcessGuard::empty())
    }
}

fn owns_port(child: &Child, port: u16) -> Result<bool> {
    let Some(pid) = child.id() else {
        return Ok(false);
    };
    match port_owner(port)? {
        Some(found) => Ok(found == pid),
        None => {
            #[cfg(any(windows, target_os = "linux"))]
            {
                Ok(false)
            }
            #[cfg(not(any(windows, target_os = "linux")))]
            {
                let _ = pid;
                Ok(false)
            }
        }
    }
}

struct ProcessGuard {
    #[cfg(windows)]
    job: *mut std::ffi::c_void,
}

impl ProcessGuard {
    #[cfg(not(windows))]
    fn empty() -> Self {
        Self {}
    }

    #[cfg(windows)]
    fn armed(&self) -> bool {
        !self.job.is_null()
    }
}

impl Drop for ProcessGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.job.is_null() {
                CloseHandle(self.job);
            }
        }
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn prctl(option: i32, arg2: u64, arg3: u64, arg4: u64, arg5: u64) -> i32;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(attrs: *mut std::ffi::c_void, name: *const u16) -> *mut std::ffi::c_void;
    fn SetInformationJobObject(
        job: *mut std::ffi::c_void,
        class: i32,
        info: *const std::ffi::c_void,
        len: u32,
    ) -> i32;
    fn AssignProcessToJobObject(job: *mut std::ffi::c_void, process: *mut std::ffi::c_void) -> i32;
    fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
}

#[cfg(windows)]
#[repr(C)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[cfg(windows)]
#[link(name = "psapi")]
unsafe extern "system" {
    fn GetProcessMemoryInfo(
        process: *mut std::ffi::c_void,
        counters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
}

#[cfg(windows)]
#[link(name = "iphlpapi")]
unsafe extern "system" {
    fn GetExtendedTcpTable(
        table: *mut std::ffi::c_void,
        size: *mut u32,
        order: i32,
        family: u32,
        class: i32,
        reserved: u32,
    ) -> u32;
}

#[cfg(windows)]
fn contain_raw(process: std::os::windows::io::RawHandle) -> Result<ProcessGuard> {
    #[repr(C)]
    struct BasicLimit {
        per_process_user_time: i64,
        per_job_user_time: i64,
        limit_flags: u32,
        _pad0: u32,
        min_ws: usize,
        max_ws: usize,
        active_process_limit: u32,
        _pad1: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }
    #[repr(C)]
    struct IoCounters {
        reads: u64,
        writes: u64,
        other: u64,
        read_bytes: u64,
        write_bytes: u64,
        other_bytes: u64,
    }
    #[repr(C)]
    struct ExtendedLimit {
        basic: BasicLimit,
        io: IoCounters,
        process_memory: usize,
        job_memory: usize,
        peak_process: usize,
        peak_job: usize,
    }

    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
    unsafe {
        let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
        if job.is_null() {
            return Ok(ProcessGuard {
                job: std::ptr::null_mut(),
            });
        }
        let mut info = ExtendedLimit {
            basic: BasicLimit {
                per_process_user_time: 0,
                per_job_user_time: 0,
                limit_flags: JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
                _pad0: 0,
                min_ws: 0,
                max_ws: 0,
                active_process_limit: 0,
                _pad1: 0,
                affinity: 0,
                priority_class: 0,
                scheduling_class: 0,
            },
            io: IoCounters {
                reads: 0,
                writes: 0,
                other: 0,
                read_bytes: 0,
                write_bytes: 0,
                other_bytes: 0,
            },
            process_memory: 0,
            job_memory: 0,
            peak_process: 0,
            peak_job: 0,
        };
        let configured = SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            &mut info as *mut ExtendedLimit as *const std::ffi::c_void,
            std::mem::size_of::<ExtendedLimit>() as u32,
        );
        if configured == 0 || AssignProcessToJobObject(job, process) == 0 {
            CloseHandle(job);
            return Ok(ProcessGuard {
                job: std::ptr::null_mut(),
            });
        }
        Ok(ProcessGuard { job })
    }
}

fn port_owner(port: u16) -> Result<Option<u32>> {
    #[cfg(windows)]
    {
        windows_listener_pid(port)
    }
    #[cfg(target_os = "linux")]
    {
        linux_listener_pid(port)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = port;
        Ok(None)
    }
}

#[cfg(windows)]
fn windows_listener_pid(port: u16) -> Result<Option<u32>> {
    #[repr(C)]
    struct Row {
        state: u32,
        local_addr: u32,
        local_port: u32,
        remote_addr: u32,
        remote_port: u32,
        owning_pid: u32,
    }
    const AF_INET: u32 = 2;
    const TCP_TABLE_OWNER_PID_LISTENER: i32 = 3;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    unsafe {
        let mut size = 0u32;
        let first = GetExtendedTcpTable(
            std::ptr::null_mut(),
            &mut size,
            0,
            AF_INET,
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        );
        if first != ERROR_INSUFFICIENT_BUFFER && first != 0 {
            bail!("cannot inspect the loopback listener");
        }
        let mut buffer = vec![0u8; size as usize];
        let status = GetExtendedTcpTable(
            buffer.as_mut_ptr() as *mut std::ffi::c_void,
            &mut size,
            0,
            AF_INET,
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        );
        if status != 0 {
            bail!("cannot inspect the loopback listener");
        }
        if buffer.len() < 4 {
            return Ok(None);
        }
        let count = u32::from_le_bytes(buffer[..4].try_into().unwrap_or([0; 4])) as usize;
        let rows = &buffer[4..];
        let row_size = std::mem::size_of::<Row>();
        for index in 0..count {
            let start = index * row_size;
            let end = start + row_size;
            if end > rows.len() {
                break;
            }
            let row: Row = std::ptr::read_unaligned(rows[start..end].as_ptr() as *const Row);
            let found = u16::from_be((row.local_port & 0xFFFF) as u16);
            let loopback = u32::from_le_bytes([127, 0, 0, 1]);
            if found == port && row.local_addr == loopback {
                return Ok(Some(row.owning_pid));
            }
        }
        Ok(None)
    }
}

#[cfg(target_os = "linux")]
fn linux_listener_pid(port: u16) -> Result<Option<u32>> {
    let text = fs::read_to_string("/proc/net/tcp").context("cannot inspect loopback listeners")?;
    let needle = format!("0100007F:{port:04X}");
    for line in text.lines().skip(1) {
        let mut fields = line.split_whitespace();
        let Some(local) = fields.nth(1) else {
            continue;
        };
        if !local.eq_ignore_ascii_case(&needle) {
            continue;
        }
        let Some(inode) = fields.nth(7) else {
            continue;
        };
        if let Some(pid) = linux_pid_for_socket(inode) {
            return Ok(Some(pid));
        }
    }
    Ok(None)
}

#[cfg(target_os = "linux")]
fn linux_pid_for_socket(inode: &str) -> Option<u32> {
    let target = format!("socket:[{inode}]");
    let proc = fs::read_dir("/proc").ok()?;
    for entry in proc.flatten() {
        let name = entry.file_name();
        let Ok(pid) = name.to_string_lossy().parse::<u32>() else {
            continue;
        };
        let fd_dir = entry.path().join("fd");
        let fds = fs::read_dir(fd_dir).ok();
        let Some(fds) = fds else {
            continue;
        };
        for fd in fds.flatten() {
            if fs::read_link(fd.path())
                .ok()
                .and_then(|path| path.to_str().map(str::to_string))
                == Some(target.clone())
            {
                return Some(pid);
            }
        }
    }
    None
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
        assert!(critical_owned_memory(&json!({
            "os":"linux", "physical_available_mib":9000,
            "linux_memory_psi":{"full_avg10_percent":5.1}
        }))
        .is_some());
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
        let guard = contain_raw(child.as_raw_handle()).unwrap();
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
}
