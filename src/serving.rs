//! Opt-in KS serving features for an owned native backend: the persistent
//! disk prompt-cache tier, idle sleep, adaptive speculative drafting, the
//! `/v1/decision` scoring sequences and KV-shift prompt reuse.
//!
//! Every flag is checked against the probed native `--help` before launch, so a
//! binary without the feature fails closed instead of silently dropping it.
//! Nothing here loads a model, touches another process or records a local path.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_CACHE_DISK_GIB: u32 = 4096;
const MAX_SLEEP_IDLE_SECONDS: u32 = 86_400;
// The native server refuses 1 or 2 extra sequences; 0 means disabled.
const MIN_DECISION_SEQS: u32 = 3;
const MAX_DECISION_SEQS: u32 = 64;
const MAX_CACHE_REUSE_TOKENS: u32 = 65_536;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ServingOptions {
    /// Directory for the content-addressed prompt cache disk tier.
    pub cache_disk: Option<PathBuf>,
    /// LRU limit for that tier in GiB; requires `cache_disk`.
    pub cache_disk_limit_gib: Option<u32>,
    /// The native server sleeps after this many idle seconds.
    pub sleep_idle_seconds: Option<u32>,
    /// Pick the speculative draft size each step from measured acceptance.
    pub spec_adaptive: bool,
    /// Comma-separated native speculative decoding types, e.g. `draft-mtp` or `ngram-cache`.
    pub spec_type: Option<String>,
    /// Extra sequences reserved for `POST /v1/decision`.
    pub decision_seqs: Option<u32>,
    /// Minimum chunk size for KV-shift prompt reuse.
    pub cache_reuse: Option<u32>,
    /// Working-set cap for the engine process in MiB (Windows Job Object); not an
    /// engine flag, enforced by the owned-child containment.
    pub host_ram_cap_mib: Option<u64>,
    /// Optional heat persistence file for MoE expert cache warm startup (<100 KB).
    pub moe_heat_file: Option<PathBuf>,
    /// Share of MoE cache misses computed on the CPU concurrently (0.0..1.0).
    pub moe_cache_cpu_share: Option<f32>,
    /// Next-layer cold experts prefetched asynchronously per decode layer (0 disables).
    pub moe_prefetch: Option<u32>,
    /// Opt-in cache-aware MoE routing `(top_j_exact, top_m_window)`.
    pub moe_cache_route: Option<(u32, u32)>,
}

/// How closely expert routing follows the model on a machine that cannot hold every expert in memory.
///
/// `Exact` uses the experts the model picks. The other two keep the model's top `J` picks and fill
/// the remaining slots from experts that are already in memory, chosen inside the model's top `M`.
/// That removes most expert uploads and disk reads per token, and it changes the output slightly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum SpeedMode {
    /// The model's own expert choices, bit-exact routing.
    Exact,
    /// Keep the top 4 choices exact, fill the rest from loaded experts within the top 32.
    Balanced,
    /// Keep the top 2 choices exact, fill the rest from loaded experts within the top 16.
    Fast,
}

impl SpeedMode {
    /// Cache-aware routing `(top_j_exact, top_m_window)` for this mode.
    pub fn cache_route(self) -> Option<(u32, u32)> {
        match self {
            Self::Exact => None,
            Self::Balanced => Some((4, 32)),
            Self::Fast => Some((2, 16)),
        }
    }
}

/// Speculative-decoding types auto-tune picks when the user gave none.
///
/// The MTP draft head is never picked automatically. It was slower in every measurement on a
/// 16 GB card: 34.9 tok/s against 44.5 on a 19.7 GB model at 83% acceptance, and 1.10 against 1.92
/// (0.64 against 1.25 with exact routing) on a 71 GB model paged from disk. Its extra context also
/// takes VRAM the expert cache would use. `--spec-type draft-mtp` still turns it on.
pub fn auto_spec_type(has_mtp_head: bool) -> &'static str {
    if has_mtp_head {
        "ngram-mod"
    } else {
        "ngram-mod,ngram-cache"
    }
}

/// Cache-aware routing to launch with. An explicit `J` wins (0 turns routing off), then the speed
/// mode, then the balanced preset when auto-tuning asked for a default.
pub fn resolve_cache_route(
    explicit_j: Option<u32>,
    explicit_m: Option<u32>,
    speed: Option<SpeedMode>,
    auto_default: bool,
) -> Option<(u32, u32)> {
    match (explicit_j, speed) {
        (Some(0), _) => None,
        (Some(j), _) => Some((j, explicit_m.unwrap_or(0))),
        (None, Some(mode)) => mode.cache_route(),
        (None, None) if auto_default => SpeedMode::Balanced.cache_route(),
        (None, None) => None,
    }
}

#[derive(Debug)]
pub struct ServingLaunch {
    pub args: Vec<OsString>,
    /// Environment for the engine process (switches the engine reads from its environment).
    pub env: Vec<(&'static str, String)>,
    pub receipt: Value,
}

/// Engine switch: largest prompt batch, in tokens, that also uses cache-aware routing.
pub const ROUTE_BATCH_ENV: &str = "LLAMA_MOE_ROUTE_BATCH";
/// The engine's limit for the expert cache is 32 tokens per batch; routing follows it.
pub const ROUTE_BATCH_TOKENS: u32 = 32;

/// Prompt-batch routing goes with cache-aware routing: once the user accepts routed expert choices
/// while generating, routing short prompt batches too cut the wait for the first token on a 71 GB
/// model from 16.9 s to 10.1 s (40/40 answers) and on its 54 GB quant from 6.6 s to 4.7 s (38/40 both
/// ways), with decode speed unchanged. A value already in the environment wins, so setting it to
/// `8` there keeps prompt batches on exact routing. Engines without the switch ignore it.
pub fn route_batch_env(
    route: Option<(u32, u32)>,
    already_set: bool,
) -> Vec<(&'static str, String)> {
    match route {
        Some((j, _)) if j > 0 && !already_set => {
            vec![(ROUTE_BATCH_ENV, ROUTE_BATCH_TOKENS.to_string())]
        }
        _ => Vec::new(),
    }
}

impl ServingOptions {
    pub fn active(&self) -> bool {
        self.cache_disk.is_some()
            || self.cache_disk_limit_gib.is_some()
            || self.sleep_idle_seconds.is_some()
            || self.spec_adaptive
            || self.spec_type.is_some()
            || self.decision_seqs.is_some()
            || self.cache_reuse.is_some()
            || self.host_ram_cap_mib.is_some()
            || self.moe_heat_file.is_some()
            || self.moe_cache_cpu_share.is_some()
            || self.moe_prefetch.is_some()
            || self.moe_cache_route.is_some()
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(cap) = self.host_ram_cap_mib {
            crate::memory_profile::host_ram_cap_mib(cap)?;
        }
        if let Some(limit) = self.cache_disk_limit_gib {
            ensure!(
                self.cache_disk.is_some(),
                "disk cache limit requires a disk cache directory"
            );
            ensure!(
                (1..=MAX_CACHE_DISK_GIB).contains(&limit),
                "disk cache limit must be 1..{MAX_CACHE_DISK_GIB} GiB"
            );
        }
        if let Some(seconds) = self.sleep_idle_seconds {
            ensure!(
                (1..=MAX_SLEEP_IDLE_SECONDS).contains(&seconds),
                "idle sleep must be 1..{MAX_SLEEP_IDLE_SECONDS} seconds"
            );
        }
        if let Some(seqs) = self.decision_seqs {
            ensure!(
                (MIN_DECISION_SEQS..=MAX_DECISION_SEQS).contains(&seqs),
                "decision sequences must be {MIN_DECISION_SEQS}..{MAX_DECISION_SEQS}"
            );
        }
        if let Some(tokens) = self.cache_reuse {
            ensure!(
                tokens <= MAX_CACHE_REUSE_TOKENS,
                "cache reuse chunk must be at most {MAX_CACHE_REUSE_TOKENS} tokens"
            );
        }
        if let Some(kinds) = &self.spec_type {
            ensure!(
                !kinds.is_empty()
                    && kinds.len() <= 128
                    && kinds.split(',').all(|k| !k.is_empty()
                        && k.chars()
                            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')),
                "speculative type must be a comma-separated list of lowercase names"
            );
        }
        if let Some(share) = self.moe_cache_cpu_share {
            ensure!(
                share.is_finite() && (0.0..=1.0).contains(&share),
                "moe-cache-cpu-share must be between 0.0 and 1.0"
            );
        }
        if let Some(prefetch) = self.moe_prefetch {
            ensure!(prefetch <= 64, "moe-prefetch must be at most 64");
        }
        if let Some((j, m)) = self.moe_cache_route {
            ensure!((1..=64).contains(&j), "moe-cache-route-j must be 1..64");
            ensure!(
                m == 0 || (m > j && m <= 512),
                "moe-cache-route-m must be 0 or > j (<= 512)"
            );
        }
        Ok(())
    }

    /// `(flag, value, probe capability)` for every requested feature.
    fn flags(&self) -> Result<Vec<(&'static str, Option<OsString>, &'static str)>> {
        self.validate()?;
        let mut flags = Vec::new();
        if let Some(dir) = &self.cache_disk {
            let dir = resolve_existing_dir(dir)?;
            flags.push(("--cache-disk", Some(dir.into_os_string()), "cache_disk"));
            if let Some(limit) = self.cache_disk_limit_gib {
                flags.push((
                    "--cache-disk-limit",
                    Some(limit.to_string().into()),
                    "cache_disk",
                ));
            }
        }
        if let Some(seconds) = self.sleep_idle_seconds {
            flags.push((
                "--sleep-idle-seconds",
                Some(seconds.to_string().into()),
                "sleep_idle",
            ));
        }
        if self.spec_adaptive {
            flags.push(("--spec-adaptive", None, "spec_adaptive"));
        }
        if let Some(kinds) = &self.spec_type {
            flags.push(("--spec-type", Some(kinds.clone().into()), "spec_type"));
        }
        if let Some(seqs) = self.decision_seqs {
            flags.push((
                "--decision-seqs",
                Some(seqs.to_string().into()),
                "decision_seqs",
            ));
        }
        if let Some(tokens) = self.cache_reuse {
            flags.push((
                "--cache-reuse",
                Some(tokens.to_string().into()),
                "cache_reuse",
            ));
        }
        if let Some(heat_path) = &self.moe_heat_file {
            if let Some(parent) = heat_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                let _ = resolve_existing_dir(parent)?;
            }
            flags.push((
                "--moe-heat-file",
                Some(heat_path.as_os_str().to_os_string()),
                "moe_heat_file",
            ));
        }
        if let Some(share) = self.moe_cache_cpu_share {
            flags.push((
                "--moe-cache-cpu-share",
                Some(format!("{share:.3}").into()),
                "moe_cache_cpu_share",
            ));
        }
        if let Some(prefetch) = self.moe_prefetch {
            flags.push((
                "--moe-prefetch",
                Some(prefetch.to_string().into()),
                "moe_prefetch",
            ));
        }
        if let Some((j, m)) = self.moe_cache_route {
            flags.push((
                "--moe-cache-route-j",
                Some(j.to_string().into()),
                "moe_cache_route_j",
            ));
            if m > 0 {
                flags.push((
                    "--moe-cache-route-m",
                    Some(m.to_string().into()),
                    "moe_cache_route_m",
                ));
            }
        }
        Ok(flags)
    }

    /// Fail closed on any flag the probed binary does not advertise.
    /// The receipt names enabled features but never the cache directory.
    pub fn prepare(&self, capabilities: &Value) -> Result<ServingLaunch> {
        if !self.active() {
            return Ok(ServingLaunch {
                args: Vec::new(),
                env: Vec::new(),
                receipt: Value::Null,
            });
        }
        let mut args = Vec::new();
        let mut enabled = Vec::new();
        for (flag, value, capability) in self.flags()? {
            ensure!(
                capabilities[capability] == true,
                "selected native backend does not advertise serving flag {flag}"
            );
            args.push(OsString::from(flag));
            if let Some(value) = value {
                args.push(value);
            }
            enabled.push(flag);
        }
        let env = route_batch_env(
            self.moe_cache_route,
            std::env::var_os(ROUTE_BATCH_ENV).is_some(),
        );
        Ok(ServingLaunch {
            args,
            env: env.clone(),
            receipt: json!({
                "engine_environment": env.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>(),
                "schema": "twarok.serving_options.v1",
                "backend_flags_verified": true,
                "enabled_flags": enabled,
                "cache_disk_enabled": self.cache_disk.is_some(),
                "cache_disk_limit_gib": self.cache_disk_limit_gib,
                "sleep_idle_seconds": self.sleep_idle_seconds,
                "spec_adaptive": self.spec_adaptive,
                "spec_type": self.spec_type,
                "decision_seqs": self.decision_seqs,
                "cache_reuse_tokens": self.cache_reuse,
                "host_ram_cap_mib": self.host_ram_cap_mib,
                "moe_heat_file_enabled": self.moe_heat_file.is_some(),
                "moe_cache_cpu_share": self.moe_cache_cpu_share,
                "moe_prefetch": self.moe_prefetch,
                "moe_cache_route": self.moe_cache_route,
                "note": "Flags were verified against the native --help only. Disk-cache hits, sleep transitions, draft acceptance and decision scoring are runtime behaviour of the native engine and are not attested by this preflight."
            }),
        })
    }
}

fn resolve_existing_dir(path: &Path) -> Result<PathBuf> {
    let meta = fs::metadata(path).context("disk cache directory missing")?;
    ensure!(meta.is_dir(), "disk cache path is not a directory");
    let canonical = fs::canonicalize(path).context("disk cache path is unavailable")?;
    Ok(crate::backend::plain_absolute(&canonical))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_spec_type_never_picks_the_mtp_draft() {
        assert_eq!(auto_spec_type(true), "ngram-mod");
        assert_eq!(auto_spec_type(false), "ngram-mod,ngram-cache");
    }

    #[test]
    fn prompt_batch_routing_follows_cache_routing_and_yields_to_the_environment() {
        assert_eq!(
            route_batch_env(Some((4, 32)), false),
            vec![(ROUTE_BATCH_ENV, "32".to_string())]
        );
        assert!(route_batch_env(Some((4, 32)), true).is_empty());
        assert!(route_batch_env(Some((0, 32)), false).is_empty());
        assert!(route_batch_env(None, false).is_empty());
    }

    #[test]
    fn cache_route_follows_explicit_flag_then_speed_then_auto_default() {
        assert_eq!(resolve_cache_route(None, None, None, false), None);
        assert_eq!(resolve_cache_route(None, None, None, true), Some((4, 32)));
        assert_eq!(
            resolve_cache_route(None, None, Some(SpeedMode::Exact), true),
            None
        );
        assert_eq!(
            resolve_cache_route(None, None, Some(SpeedMode::Fast), false),
            Some((2, 16))
        );
        assert_eq!(
            resolve_cache_route(Some(3), None, Some(SpeedMode::Fast), true),
            Some((3, 0))
        );
        assert_eq!(
            resolve_cache_route(Some(3), Some(24), None, false),
            Some((3, 24))
        );
        assert_eq!(
            resolve_cache_route(Some(0), Some(24), Some(SpeedMode::Fast), true),
            None
        );
    }

    fn all_capabilities() -> Value {
        json!({
            "cache_disk": true,
            "sleep_idle": true,
            "spec_adaptive": true,
            "spec_type": true,
            "decision_seqs": true,
            "cache_reuse": true
        })
    }

    fn scratch_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("twarok-serving-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn host_ram_cap_is_validated_and_adds_no_engine_args() {
        let floor = crate::memory_profile::ram_floor_mib();
        let too_small = ServingOptions {
            host_ram_cap_mib: Some(floor + 1023),
            ..ServingOptions::default()
        };
        assert!(too_small.validate().is_err());
        let capped = ServingOptions {
            host_ram_cap_mib: Some(floor + 1024),
            ..ServingOptions::default()
        };
        capped.validate().unwrap();
        assert!(capped.active());
        let launch = capped.prepare(&json!({})).unwrap();
        assert!(launch.args.is_empty(), "{:?}", launch.args);
        assert_eq!(launch.receipt["host_ram_cap_mib"], json!(floor + 1024));
    }

    #[test]
    fn default_options_add_nothing_and_need_no_capabilities() {
        let launch = ServingOptions::default().prepare(&json!({})).unwrap();
        assert!(launch.args.is_empty());
        assert!(launch.receipt.is_null());
        assert!(!ServingOptions::default().active());
    }

    #[test]
    fn rejects_unbounded_or_inconsistent_values_before_probing() {
        let limit_without_dir = ServingOptions {
            cache_disk_limit_gib: Some(4),
            ..Default::default()
        };
        assert!(limit_without_dir.validate().is_err());
        for bad in [
            ServingOptions {
                sleep_idle_seconds: Some(0),
                ..Default::default()
            },
            ServingOptions {
                decision_seqs: Some(2),
                ..Default::default()
            },
            ServingOptions {
                cache_reuse: Some(MAX_CACHE_REUSE_TOKENS + 1),
                ..Default::default()
            },
        ] {
            assert!(bad.validate().is_err());
            assert!(bad.prepare(&all_capabilities()).is_err());
        }
    }

    #[test]
    fn speculative_type_is_validated_and_gated() {
        for bad in ["", "Draft-MTP", "draft mtp", "a,,b", "x;rm"] {
            let options = ServingOptions {
                spec_type: Some(bad.into()),
                ..Default::default()
            };
            assert!(options.validate().is_err(), "{bad:?}");
        }
        let options = ServingOptions {
            spec_type: Some("draft-mtp,ngram-cache".into()),
            ..Default::default()
        };
        let launch = options.prepare(&all_capabilities()).unwrap();
        let args: Vec<String> = launch
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args, ["--spec-type", "draft-mtp,ngram-cache"]);
        assert_eq!(launch.receipt["spec_type"], "draft-mtp,ngram-cache");
        let mut capabilities = all_capabilities();
        capabilities["spec_type"] = json!(false);
        assert!(options.prepare(&capabilities).is_err());
    }

    #[test]
    fn missing_cache_directory_fails_before_launch() {
        let missing =
            std::env::temp_dir().join(format!("twarok-serving-missing-{}", std::process::id()));
        let options = ServingOptions {
            cache_disk: Some(missing),
            cache_disk_limit_gib: Some(2),
            ..Default::default()
        };
        let error = options.prepare(&all_capabilities()).unwrap_err();
        assert!(error.to_string().contains("disk cache directory"));
    }

    #[test]
    fn fails_closed_when_the_backend_lacks_a_requested_flag() {
        let options = ServingOptions {
            spec_adaptive: true,
            decision_seqs: Some(8),
            ..Default::default()
        };
        let mut capabilities = all_capabilities();
        capabilities["spec_adaptive"] = json!(false);
        let error = options.prepare(&capabilities).unwrap_err();
        assert!(error.to_string().contains("--spec-adaptive"));
        assert!(options.prepare(&json!({})).is_err());
    }

    #[test]
    fn emits_only_requested_flags_and_keeps_the_path_out_of_the_receipt() {
        let dir = scratch_dir("cache");
        let options = ServingOptions {
            cache_disk: Some(dir.clone()),
            cache_disk_limit_gib: Some(8),
            sleep_idle_seconds: Some(600),
            spec_adaptive: true,
            spec_type: None,
            decision_seqs: Some(8),
            cache_reuse: Some(256),
            host_ram_cap_mib: None,
            moe_heat_file: None,
            ..Default::default()
        };
        let launch = options.prepare(&all_capabilities()).unwrap();
        let args: Vec<String> = launch
            .args
            .iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        let pairs = |flag: &str, value: &str| {
            args.windows(2)
                .any(|pair| pair[0] == flag && pair[1] == value)
        };
        assert!(pairs("--cache-disk-limit", "8"));
        assert!(pairs("--sleep-idle-seconds", "600"));
        assert!(pairs("--decision-seqs", "8"));
        assert!(pairs("--cache-reuse", "256"));
        assert!(args.iter().any(|arg| arg == "--spec-adaptive"));
        let index = args.iter().position(|arg| arg == "--cache-disk").unwrap();
        assert!(Path::new(&args[index + 1]).is_dir());
        assert!(!args[index + 1].starts_with(r"\\?\"));
        assert_eq!(launch.receipt["cache_disk_enabled"], true);
        assert_eq!(launch.receipt["enabled_flags"].as_array().unwrap().len(), 6);
        assert!(!launch
            .receipt
            .to_string()
            .contains(&dir.file_name().unwrap().to_string_lossy().into_owned()));

        let only_sleep = ServingOptions {
            sleep_idle_seconds: Some(30),
            ..Default::default()
        };
        let launch = only_sleep.prepare(&all_capabilities()).unwrap();
        assert_eq!(launch.args.len(), 2);
        assert_eq!(launch.receipt["cache_disk_enabled"], false);
        let _ = fs::remove_dir(dir);
    }

    #[test]
    fn gates_and_emits_moe_hybrid_prefetch_and_cache_route_flags() {
        let mut caps = all_capabilities();
        caps["moe_cache_cpu_share"] = json!(true);
        caps["moe_prefetch"] = json!(true);
        caps["moe_cache_route_j"] = json!(true);
        caps["moe_cache_route_m"] = json!(true);
        let opts = ServingOptions {
            moe_cache_cpu_share: Some(0.25),
            moe_prefetch: Some(2),
            moe_cache_route: Some((4, 16)),
            ..Default::default()
        };
        let launch = opts.prepare(&caps).unwrap();
        let rendered: Vec<String> = launch
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(rendered
            .windows(2)
            .any(|w| w == ["--moe-cache-cpu-share", "0.250"]));
        assert!(rendered.windows(2).any(|w| w == ["--moe-prefetch", "2"]));
        assert!(rendered
            .windows(2)
            .any(|w| w == ["--moe-cache-route-j", "4"]));
        assert!(rendered
            .windows(2)
            .any(|w| w == ["--moe-cache-route-m", "16"]));

        caps["moe_cache_route_j"] = json!(false);
        assert!(opts.prepare(&caps).is_err());
    }
}
