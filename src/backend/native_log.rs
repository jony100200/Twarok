//! What the native engine prints: MoE expert-cache traffic counters, failure
//! classes, and bounded capture of its output. Raw output is never retained.

#[allow(unused_imports)]
use super::managed::*;
#[allow(unused_imports)]
use super::process::*;
#[allow(unused_imports)]
use super::smoke::*;
#[allow(unused_imports)]
use super::watchdog::*;
use super::*;

#[derive(Default)]
pub(super) struct NativeOffload {
    pub(super) layers: Option<u32>,
    pub(super) total_layers: Option<u32>,
    pub(super) moe_cache_allocated_mib: Option<f64>,
    ple_mapped_bytes: Option<u64>,
    ple_mapping_conflict: bool,
    pub(super) moe_small: Option<MoeTraffic>,
    pub(super) moe_large: Option<MoeTraffic>,
    pub(super) native_failure_class: Option<&'static str>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct MoeTraffic {
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) uploaded_mib: f64,
}

impl MoeTraffic {
    pub(super) fn merge(self, other: Self) -> Self {
        Self {
            hits: self.hits.saturating_add(other.hits),
            misses: self.misses.saturating_add(other.misses),
            uploaded_mib: self.uploaded_mib + other.uploaded_mib,
        }
    }
}

pub(super) fn parse_moe_traffic(text: &str) -> Option<(bool, MoeTraffic)> {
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

pub(super) fn native_failure_class(text: &str) -> Option<&'static str> {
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

impl NativeOffload {
    pub(super) fn observe(&mut self, line: &[u8]) {
        let Ok(text) = std::str::from_utf8(line) else {
            return;
        };
        if self.native_failure_class.is_none() {
            self.native_failure_class = native_failure_class(text);
        }
        if let Some((_, raw)) = text.split_once("KS PLE mapped bytes = ") {
            match raw.trim().parse::<u64>() {
                Ok(bytes) if bytes > 0 => self.record_ple_mapping(bytes),
                _ => self.ple_mapping_conflict = true,
            }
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

    fn record_ple_mapping(&mut self, bytes: u64) {
        if self
            .ple_mapped_bytes
            .is_some_and(|previous| previous != bytes)
        {
            self.ple_mapping_conflict = true;
        }
        self.ple_mapped_bytes = Some(bytes);
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.ple_mapping_conflict |= other.ple_mapping_conflict;
        if let Some(bytes) = other.ple_mapped_bytes {
            self.record_ple_mapping(bytes);
        }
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

    pub(super) fn receipt(&self) -> Value {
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
            "ple_mapped_bytes_reported": self.ple_mapped_bytes.filter(|_| !self.ple_mapping_conflict),
            "ple_mapping_conflict": self.ple_mapping_conflict,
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
pub(super) async fn capture_native_output<R: AsyncRead + Unpin>(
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
