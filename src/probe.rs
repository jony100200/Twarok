use anyhow::{bail, ensure, Context, Result};
use clap::ValueEnum;
use serde_json::{json, Value};
use std::{collections::HashSet, path::Path, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    process::Command,
    time::timeout,
};

const PROBE_SECONDS: u64 = 12;
const MAX_OUTPUT_BYTES: usize = 512 * 1024;

#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq, ValueEnum)]
pub enum BackendKind {
    #[default]
    Auto,
    Cpu,
    Sycl,
    Vulkan,
    Cuda,
}

impl BackendKind {
    fn matches(self, id: &str) -> bool {
        match self {
            Self::Auto => matches!(
                device_backend(id),
                Some(Self::Sycl | Self::Vulkan | Self::Cuda)
            ),
            Self::Cpu => false,
            kind => device_backend(id) == Some(kind),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub id: String,
    pub name: String,
    pub total_mb: u64,
    pub free_mb: u64,
}

#[derive(Debug)]
pub struct ProbeReport {
    pub version: String,
    pub devices: Vec<Device>,
    pub devices_checked: bool,
    pub help_checked: bool,
    help: String,
}

impl ProbeReport {
    pub fn to_json(&self) -> Value {
        let backend = classify_server_backend(&self.devices, self.devices_checked);
        json!({
            "schema": "twarok.backend_probe.v1",
            "version": self.version,
            "backend": backend,
            "devices_checked": self.devices_checked,
            "help_checked": self.help_checked,
            "devices": self.devices.iter().map(|device| json!({
                "id": device.id, "name": device.name,
                "total_mb": device.total_mb, "free_mb": device.free_mb
            })).collect::<Vec<_>>(),
            "capabilities": {
                "device": has_flag(&self.help, "--device"),
                "load_mode": has_flag(&self.help, "--load-mode"),
                "lazy_mode": has_flag(&self.help, "--lazy-mode") || has_flag(&self.help, "--tensor-read-lazy"),
                "cache_ram": has_flag(&self.help, "--cache-ram"),
                "cache_type_k": has_flag(&self.help, "--cache-type-k"),
                "cache_type_v": has_flag(&self.help, "--cache-type-v"),
                "flash_attn": has_flag(&self.help, "--flash-attn"),
                "batch_size": has_flag(&self.help, "--batch-size"),
                "ubatch_size": has_flag(&self.help, "--ubatch-size"),
                "kv_offload": has_flag(&self.help, "--kv-offload"),
                "parallel": has_flag(&self.help, "--parallel"),
                "no_host": has_flag(&self.help, "--no-host"),
                "n_cpu_moe": has_flag(&self.help, "--n-cpu-moe"),
                "cpu_moe": has_flag(&self.help, "--cpu-moe"),
                "moe_cache_mib": has_flag(&self.help, "--moe-cache-mib"),
                "moe_cache_cpu_share": has_flag(&self.help, "--moe-cache-cpu-share"),
                "moe_ram_mib": has_flag(&self.help, "--moe-ram-mib"),
                "moe_heat_file": has_flag(&self.help, "--moe-heat-file"),
                "moe_prefetch": has_flag(&self.help, "--moe-prefetch"),
                "moe_cache_route_j": has_flag(&self.help, "--moe-cache-route-j"),
                "moe_cache_route_m": has_flag(&self.help, "--moe-cache-route-m"),
                "native_fit": has_flag(&self.help, "--fit") && has_flag(&self.help, "--fit-target") && has_flag(&self.help, "--fit-ctx"),
                "decision_seqs": has_flag(&self.help, "--decision-seqs"),
                "cache_disk": has_flag(&self.help, "--cache-disk") && has_flag(&self.help, "--cache-disk-limit"),
                "sleep_idle": has_flag(&self.help, "--sleep-idle-seconds"),
                "spec_adaptive": has_flag(&self.help, "--spec-adaptive"),
                "spec_type": has_flag(&self.help, "--spec-type"),
                "cache_reuse": has_flag(&self.help, "--cache-reuse"),
            },
            "note": "Read-only process probing; no model weights loaded or inference measured."
        })
    }

    /// Fail closed for missing native flags and any unverified GPU selection.
    pub fn select_device(
        &self,
        requested_backend: BackendKind,
        requested_device: Option<&str>,
        gpu_layers: u32,
    ) -> Result<Option<String>> {
        ensure!(self.help_checked, "backend --help could not be verified");
        for flag in [
            "--model",
            "--host",
            "--port",
            "--ctx-size",
            "--n-gpu-layers",
        ] {
            ensure!(
                has_flag(&self.help, flag),
                "backend does not advertise {flag}"
            );
        }
        if requested_backend == BackendKind::Cpu {
            ensure!(gpu_layers == 0, "CPU backend cannot request GPU layers");
            ensure!(
                requested_device.is_none(),
                "CPU backend cannot select a GPU"
            );
            return Ok(None);
        }
        let wants_gpu =
            gpu_layers > 0 || requested_device.is_some() || requested_backend != BackendKind::Auto;
        if !wants_gpu {
            return Ok(None);
        }
        ensure!(self.devices_checked, "backend device enumeration failed");
        ensure!(
            has_flag(&self.help, "--device"),
            "backend does not advertise --device"
        );
        let candidates: Vec<_> = self
            .devices
            .iter()
            .filter(|d| requested_backend.matches(&d.id))
            .collect();
        ensure!(
            !candidates.is_empty(),
            "requested GPU backend has no enumerated devices"
        );
        let selected = if let Some(id) = requested_device {
            ensure!(
                valid_device_id(id),
                "device id must contain only safe ASCII letters, numbers, underscores, hyphens, dots or colons"
            );
            candidates
                .into_iter()
                .find(|d| d.id.eq_ignore_ascii_case(id))
                .with_context(|| format!("requested GPU device {id} was not enumerated"))?
        } else {
            // Prefer an Intel SYCL build when auto-selecting; never guess free capacity.
            candidates
                .into_iter()
                .max_by_key(|d| {
                    (
                        match device_backend(&d.id) {
                            Some(BackendKind::Sycl) => 3_u8,
                            Some(BackendKind::Vulkan) => 2,
                            Some(BackendKind::Cuda) => 1,
                            _ => 0,
                        },
                        d.free_mb,
                    )
                })
                .context("no compatible GPU device")?
        };
        ensure!(selected.free_mb > 0, "selected GPU reports no free VRAM");
        Ok(Some(selected.id.clone()))
    }
}

pub async fn probe_server_binary(binary: &Path) -> Result<ProbeReport> {
    ensure!(binary.is_file(), "backend executable is missing");
    let version = run_flag(binary, "--version")
        .await
        .context("backend --version failed")?;
    ensure!(version.success, "backend --version exited unsuccessfully");
    ensure!(
        !version.truncated,
        "backend --version output exceeded the limit"
    );
    let version_line = version
        .output
        .lines()
        .find(|line| !line.trim().is_empty())
        .context("backend returned no version information")?
        .trim()
        .chars()
        .take(200)
        .collect();

    let devices = run_flag(binary, "--list-devices").await;
    let help = run_flag(binary, "--help").await;
    let (device_list, devices_checked) = match devices {
        Ok(value) if value.success && !value.truncated => {
            (parse_server_devices(&value.output), true)
        }
        _ => (Vec::new(), false),
    };
    let (help, help_checked) = match help {
        Ok(value) if value.success && !value.truncated => (value.output, true),
        _ => (String::new(), false),
    };
    Ok(ProbeReport {
        version: version_line,
        devices: device_list,
        devices_checked,
        help_checked,
        help,
    })
}

struct Output {
    success: bool,
    output: String,
    truncated: bool,
}

async fn read_bounded<R: AsyncRead + Unpin>(mut reader: R) -> std::io::Result<(Vec<u8>, bool)> {
    let mut result = Vec::new();
    let mut truncated = false;
    let mut chunk = [0_u8; 8192];
    loop {
        let count = reader.read(&mut chunk).await?;
        if count == 0 {
            break;
        }
        let remaining = MAX_OUTPUT_BYTES.saturating_sub(result.len());
        result.extend_from_slice(&chunk[..count.min(remaining)]);
        if count > remaining {
            truncated = true;
        }
    }
    Ok((result, truncated))
}

async fn run_flag(binary: &Path, flag: &str) -> Result<Output> {
    let mut child = Command::new(binary)
        .arg(flag)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("could not run backend {flag}"))?;
    let stdout = child.stdout.take().context("backend stdout unavailable")?;
    let stderr = child.stderr.take().context("backend stderr unavailable")?;
    let result = timeout(Duration::from_secs(PROBE_SECONDS), async {
        tokio::try_join!(child.wait(), read_bounded(stdout), read_bounded(stderr))
    })
    .await;
    let (status, (out, out_cut), (err, err_cut)) = match result {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(error.into());
        }
        Err(_) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            bail!("backend {flag} exceeded probe timeout");
        }
    };
    let mut output = String::from_utf8_lossy(&out).into_owned();
    if !output.is_empty() && !err.is_empty() {
        output.push('\n');
    }
    output.push_str(&String::from_utf8_lossy(&err));
    Ok(Output {
        success: status.success(),
        output,
        truncated: out_cut || err_cut,
    })
}

fn valid_device_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_-:.".contains(c))
}

fn device_backend(id: &str) -> Option<BackendKind> {
    let upper = id.to_ascii_uppercase();
    if upper.starts_with("SYCL") {
        Some(BackendKind::Sycl)
    } else if upper.starts_with("VULKAN") {
        Some(BackendKind::Vulkan)
    } else if upper.starts_with("CUDA") {
        Some(BackendKind::Cuda)
    } else {
        None
    }
}

pub fn parse_server_devices(output: &str) -> Vec<Device> {
    let mut devices = Vec::new();
    let mut seen = HashSet::new();
    for line in output.lines().take(1024) {
        let Some((id, description)) = line.trim().split_once(':') else {
            continue;
        };
        if !valid_device_id(id)
            || device_backend(id).is_none()
            || !seen.insert(id.to_ascii_lowercase())
        {
            continue;
        }
        let Some((name, sizes)) = description.trim().rsplit_once(" (") else {
            continue;
        };
        let Some(sizes) = sizes.strip_suffix(')') else {
            continue;
        };
        let Some((total, free)) = sizes.split_once(',') else {
            continue;
        };
        let Some(total) = total.trim().strip_suffix(" MiB") else {
            continue;
        };
        let Some(free) = free.trim().strip_suffix(" MiB free") else {
            continue;
        };
        let (Ok(total_mb), Ok(free_mb)) = (total.parse::<u64>(), free.parse::<u64>()) else {
            continue;
        };
        if name.is_empty() || total_mb == 0 || free_mb > total_mb {
            continue;
        }
        devices.push(Device {
            id: id.to_owned(),
            name: name.to_owned(),
            total_mb,
            free_mb,
        });
    }
    devices
}

fn classify_server_backend(devices: &[Device], checked: bool) -> &'static str {
    if !checked {
        return "unknown";
    }
    let kinds: HashSet<_> = devices
        .iter()
        .filter_map(|d| device_backend(&d.id))
        .collect();
    if kinds.len() > 1 {
        "mixed"
    } else {
        match kinds.iter().next() {
            Some(BackendKind::Sycl) => "sycl",
            Some(BackendKind::Vulkan) => "vulkan",
            Some(BackendKind::Cuda) => "cuda",
            _ => "cpu-or-unreported",
        }
    }
}

fn has_flag(help: &str, flag: &str) -> bool {
    help.match_indices(flag).any(|(index, _)| {
        let before = help.as_bytes().get(index.wrapping_sub(1)).copied();
        let after = help.as_bytes().get(index + flag.len()).copied();
        (index == 0 || before.is_some_and(|c| !c.is_ascii_alphanumeric() && c != b'-'))
            && after.is_none_or(|c| !c.is_ascii_alphanumeric() && c != b'-')
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_flag_is_not_inferred_from_fit_target_or_fit_context_alone() {
        assert!(!has_flag("--fit-target MiB --fit-ctx N", "--fit"));
        assert!(has_flag(
            "--fit [on|off] --fit-target MiB --fit-ctx N",
            "--fit"
        ));
    }

    #[test]
    fn ks_serving_flags_are_detected_only_when_advertised() {
        let mut r = report(Vec::new());
        r.help = "--cache-disk PATH --cache-disk-limit N --sleep-idle-seconds SECONDS \
                  --spec-adaptive --spec-type T --decision-seqs N --cache-reuse N"
            .into();
        let capabilities = r.to_json()["capabilities"].clone();
        for key in [
            "cache_disk",
            "sleep_idle",
            "spec_adaptive",
            "spec_type",
            "decision_seqs",
            "cache_reuse",
        ] {
            assert_eq!(capabilities[key], true, "{key}");
        }
        r.help = "--cache-disk-limit N --model MODEL --cache-reuse-draft".into();
        let capabilities = r.to_json()["capabilities"].clone();
        for key in [
            "cache_disk",
            "sleep_idle",
            "spec_adaptive",
            "spec_type",
            "decision_seqs",
            "cache_reuse",
        ] {
            assert_eq!(capabilities[key], false, "{key}");
        }
    }

    fn report(devices: Vec<Device>) -> ProbeReport {
        ProbeReport {
            version: "llama.cpp test build".into(),
            devices,
            devices_checked: true,
            help_checked: true,
            help: "--model --host --port --ctx-size --n-gpu-layers --device".into(),
        }
    }
    fn device(id: &str, free_mb: u64) -> Device {
        Device {
            id: id.into(),
            name: "Test GPU".into(),
            total_mb: 24000,
            free_mb,
        }
    }
    #[test]
    fn parses_realistic_device_listing_without_guessing() {
        let parsed = parse_server_devices("Available devices:\nSYCL0: Intel Arc Pro B60 (24576 MiB, 20000 MiB free)\nVulkan0: Other GPU (8192 MiB, 4096 MiB free)\nCUDA0: Broken (1024 MiB, 2048 MiB free)\nSYCL0: Duplicate (24576 MiB, 1 MiB free)\n");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].free_mb, 20000);
        assert_eq!(parsed[1].id, "Vulkan0");
    }
    #[test]
    fn selection_is_explicit_and_prefers_sycl_in_auto() {
        let r = report(vec![device("CUDA0", 22000), device("SYCL0", 12000)]);
        assert_eq!(
            r.select_device(BackendKind::Auto, None, 20)
                .unwrap()
                .as_deref(),
            Some("SYCL0")
        );
        assert_eq!(
            r.select_device(BackendKind::Cuda, None, 20)
                .unwrap()
                .as_deref(),
            Some("CUDA0")
        );
        assert!(r
            .select_device(BackendKind::Sycl, Some("CUDA0"), 20)
            .is_err());
        assert!(r.select_device(BackendKind::Cpu, None, 20).is_err());
        assert!(r
            .select_device(BackendKind::Auto, None, 0)
            .unwrap()
            .is_none());
    }
    #[test]
    fn rejects_unknown_capabilities_or_devices() {
        let mut r = report(vec![device("SYCL0", 12000)]);
        r.help_checked = false;
        assert!(r.select_device(BackendKind::Auto, None, 0).is_err());
        r.help_checked = true;
        r.devices_checked = false;
        assert!(r.select_device(BackendKind::Sycl, None, 10).is_err());
        r.devices_checked = true;
        r.help = "--model --host --port --ctx-size --n-gpu-layers".into();
        assert!(r.select_device(BackendKind::Sycl, None, 10).is_err());
    }
    #[test]
    fn never_confuses_longer_flags_with_supported_flags() {
        assert!(!has_flag("--model-draft --device-foo", "--model"));
        assert!(!has_flag("--model-draft --device-foo", "--device"));
        assert!(has_flag("    --model MODEL", "--model"));
    }
    #[tokio::test]
    async fn refused_probe_does_not_launch_missing_binary() {
        let missing = Path::new("twarok-definitely-nonexistent-backend");
        assert!(probe_server_binary(missing).await.is_err());
    }
}
