use anyhow::Result;
use clap::{Parser, Subcommand};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};
use twarok::{
    backend::{self, Backend},
    config::Config,
    gguf,
    grant::ExecutionGrant,
    probe::{self, BackendKind},
    proxy,
    serving::ServingOptions,
};

#[derive(Parser)]
#[command(
    name = "twarok",
    about = "Standalone Rust transport for local inference"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Observe Windows/Linux RAM, commit and disk-backed paging without loading a model.
    Memory {
        #[arg(long, default_value_t = 1000)]
        sample_ms: u64,
    },
    Serve {
        #[arg(long, default_value = "127.0.0.1:8098")]
        listen: SocketAddr,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        upstream: String,
        #[arg(long, default_value_t = 8)]
        max_in_flight: usize,
        #[arg(long, default_value_t = 600)]
        upstream_timeout_seconds: u64,
        #[arg(long, default_value_t = 120)]
        stream_idle_seconds: u64,
        /// Optional controller-provided routing grant. Does not load a model.
        #[arg(long, value_name = "FILE")]
        grant_file: Option<PathBuf>,
    },
    /// Validate a trusted controller grant without serving or loading weights.
    GrantCheck {
        #[arg(long, value_name = "FILE")]
        file: PathBuf,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        upstream: String,
    },
    /// Check what this machine can run: engine, GPUs (with an OS VRAM cross-check),
    /// host RAM, and optionally the plan for one model. Loads nothing.
    Doctor {
        /// Engine binary; defaults to TWAROK_SERVER or llama-server beside twarok.
        #[arg(long, value_name = "PATH")]
        server: Option<PathBuf>,
        /// Show the placement `twarok run` would choose for this model.
        #[arg(long, value_name = "MODEL.GGUF")]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = twarok::run::DEFAULT_CONTEXT)]
        context_size: u32,
        /// Also check that an already-running upstream answers /v1/models.
        #[arg(long)]
        upstream: Option<String>,
        /// Plan for this device (e.g. Vulkan1) instead of the automatic choice.
        #[arg(long)]
        device: Option<String>,
        /// Emit the twarok.doctor.v1 JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Validate a pinned native source transfer bundle (gzip/tar + manifest) in Rust.
    /// Always read-only: never replaces engine/native.
    NativeBundle {
        #[arg(long, value_name = "BUNDLE_DIRECTORY")]
        bundle: PathBuf,
        #[arg(long, default_value = ".", value_name = "REPO_ROOT")]
        root: PathBuf,
        /// Explicitly apply only to a clean checkout after staging and verification.
        /// On ordinary failures the previous native source and manifest are restored.
        #[arg(long)]
        apply: bool,
    },
    /// Inspect or explicitly restore a prior Git-index-verifiable native source after an interrupted import.
    NativeRecover {
        #[arg(long, value_name = "JOURNAL_NAME")]
        journal: String,
        #[arg(long, default_value = ".", value_name = "REPO_ROOT")]
        root: PathBuf,
        /// Restore only the original source/manifest verified against the Git index.
        /// Quarantine new files and retain the journal for manual inspection.
        #[arg(long)]
        restore: bool,
    },
    /// Create a deterministic offline release ZIP from already-built, explicitly supplied executables.
    ReleaseBuild {
        #[arg(long)]
        host: PathBuf,
        #[arg(long)]
        native_dir: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        platform: String,
        #[arg(long, default_value = "cpu")]
        variant: String,
        #[arg(long, value_name = "PATH")]
        runtime_dir: Vec<PathBuf>,
        #[arg(long, value_name = "NAME")]
        runtime_lib: Vec<String>,
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
    /// Validate offline release ZIP hashes, manifest, runtime allowlist and archive safety.
    ReleaseVerify { archive: PathBuf },
    /// Inventory direct Windows DLL imports from an integrity-verified release ZIP without running binaries.
    ReleasePeImports { archive: PathBuf },
    /// Verify a bundled release; loads a model only with --model and --execute-model.
    ReleaseFirstRun {
        archive: PathBuf,
        #[arg(long, default_value_t = 20)]
        timeout_seconds: u64,
        /// Explicit GGUF to test using the bundle's own smoke runner.
        #[arg(long, requires = "execute_model", value_name = "MODEL.GGUF")]
        model: Option<PathBuf>,
        /// Explicit opt-in: authorizes loading the selected model.
        #[arg(long, requires = "model")]
        execute_model: bool,
        #[arg(long, default_value = "cpu")]
        backend: String,
        #[arg(long)]
        device: Option<String>,
        #[arg(long)]
        gpu_layers: Option<u32>,
        #[arg(long, default_value_t = 4096)]
        max_model_mib: u64,
        #[arg(long, default_value_t = 300)]
        model_timeout_seconds: u64,
    },
    /// Verify the pinned native engine snapshot without compiling or running models.
    NativeSnapshot {
        #[arg(long, default_value = ".", value_name = "REPO_ROOT")]
        root: PathBuf,
    },
    /// Compare verified native source inventory and pinning; not inference output parity.
    NativeParity {
        #[arg(long, default_value = ".", value_name = "REPO_ROOT")]
        root: PathBuf,
        #[arg(long)]
        require_complete: bool,
    },
    /// Rust-native privacy gate for tracked paths and public guides.
    RepositoryPrivacy {
        #[arg(long, default_value = ".", value_name = "REPO_ROOT")]
        root: PathBuf,
        /// Also inspect filename history across all reachable Git refs.
        #[arg(long)]
        history: bool,
        /// With --history, scan reachable historical Git blob contents for high-confidence credential patterns.
        #[arg(long, requires = "history")]
        secrets: bool,
    },
    Inspect {
        #[arg(value_name = "MODEL.GGUF")]
        model: PathBuf,
    },
    /// Pure-Rust evaluation harness: coding, JSON tool-call, general reasoning & concurrent batch throughput.
    Eval {
        #[arg(long, default_value = "http://127.0.0.1:8098")]
        url: String,
        #[arg(long, default_value = "default")]
        model: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: u16,
        #[arg(long, default_value_t = 4)]
        concurrency: usize,
        #[arg(long, default_value_t = 900)]
        timeout_seconds: u64,
        /// Optional native backend PID to record VmRSS/VmHWM/VmSwap and physical /proc/<pid>/io read_bytes.
        #[arg(long)]
        pid: Option<u32>,
        #[arg(long, default_value_t = false)]
        execute: bool,
    },
    /// Pure-Rust hardware calibration, filesystem check, and MoE tier fit estimator.
    Calibrate {
        #[arg(value_name = "MODEL.GGUF")]
        model: PathBuf,
        #[arg(long, value_name = "PATH")]
        server: Option<PathBuf>,
        #[arg(long, default_value_t = twarok::run::DEFAULT_CONTEXT)]
        context_size: u32,
        /// Optional path to write JSON calibration receipt.
        #[arg(long, value_name = "FILE")]
        output: Option<PathBuf>,
    },
    /// Generate coding-agent configs (claude-code, codex, opencode, zed, all) and optionally --check live tool calls.
    Connect {
        #[arg(default_value = "all")]
        target: String,
        #[arg(long, default_value = "http://127.0.0.1:8098")]
        url: String,
        #[arg(long, default_value = "default")]
        model: String,
        /// Send live loopback chat + tool-call checks against --url.
        #[arg(long, default_value_t = false)]
        check: bool,
        #[arg(long, default_value_t = 180)]
        timeout_seconds: u64,
    },
    /// Pure-Rust concurrent batch coalescer over JSONL prompts to amortize cold SSD expert loads.
    Batch {
        #[arg(long, default_value = "http://127.0.0.1:8098")]
        url: String,
        #[arg(long, default_value = "default")]
        model: String,
        #[arg(long, value_name = "IN.JSONL")]
        input: PathBuf,
        #[arg(long, value_name = "OUT.JSONL")]
        output: PathBuf,
        #[arg(long, default_value_t = 4)]
        concurrency: usize,
        #[arg(long, default_value_t = 128)]
        max_tokens: u16,
        #[arg(long, default_value_t = 900)]
        timeout_seconds: u64,
        #[arg(long)]
        pid: Option<u32>,
        #[arg(long, default_value_t = false)]
        execute: bool,
    },
    /// Header-only map of routed-expert tensors to file byte ranges. With
    /// --layer and --expert it prints the exact bytes of one expert; nothing is read.
    ExpertMap {
        #[arg(value_name = "MODEL.GGUF")]
        model: PathBuf,
        #[arg(long, requires = "expert")]
        layer: Option<u64>,
        #[arg(long, requires = "layer")]
        expert: Option<u64>,
        /// up, gate or down; all three when omitted.
        #[arg(long)]
        kind: Option<String>,
    },
    /// Model-free, bounded buffered file-read calibration for the future expert store.
    /// Does not load model weights into an inference engine or touch any server.
    IoProbe {
        #[arg(long, value_name = "FILE")]
        file: PathBuf,
        /// Read the exact bytes of these experts (LAYER:EXPERT, repeatable; up,
        /// gate and down) instead of --offset-mib/--read-mib. FILE must be a GGUF.
        #[arg(long, value_name = "LAYER:EXPERT", conflicts_with_all = ["offset_mib", "read_mib"])]
        expert: Vec<String>,
        #[arg(long, default_value_t = 0)]
        offset_mib: u64,
        #[arg(long, default_value_t = 64)]
        read_mib: u64,
        #[arg(long, default_value_t = 1024)]
        chunk_kib: usize,
        #[arg(long, default_value_t = 2)]
        workers: usize,
        #[arg(long, default_value_t = 8)]
        budget_mib: usize,
        /// Explicitly read the selected bytes; otherwise refuse.
        #[arg(long, default_value_t = false)]
        execute: bool,
        /// Evict the file from the OS page cache before probing (cold run).
        #[arg(long, visible_alias = "cold", default_value_t = false)]
        evict_page_cache: bool,
        /// Windows: bypass the OS cache with FILE_FLAG_NO_BUFFERING, sector-aligned reads.
        #[arg(long, default_value_t = false)]
        unbuffered: bool,
        /// Caller-measured volume Disk Read Bytes delta, reported as physical bytes.
        #[arg(long)]
        volume_read_bytes: Option<u64>,
    },
    /// Offline bounded routing-trace diagnostic. Never loads a model or touches a GPU.
    RouteTrace {
        #[arg(long, value_name = "TRACE")]
        trace: PathBuf,
        /// Routed expert count for this model (required, not inferred).
        #[arg(long)]
        experts: usize,
        /// Hypothetical expert slots per layer (required).
        #[arg(long)]
        cache_entries: usize,
        /// Per-layer callback count per hindsight window.
        #[arg(long, default_value_t = 64)]
        segment_callbacks: usize,
    },
    /// Offline replay of a routing trace against one expert cache shared by all layers:
    /// hit rate per cache size for LRU, a fixed hottest set and the best possible policy.
    /// Never loads a model or touches a GPU.
    RouteCacheCurve {
        #[arg(long, value_name = "TRACE")]
        trace: PathBuf,
        /// Routed expert count per layer for this model.
        #[arg(long)]
        experts: usize,
        /// Experts selected per token; trace lines with another id count are skipped.
        #[arg(long)]
        expert_used: usize,
        /// Cache sizes to replay, in expert slots, comma separated.
        #[arg(long, value_delimiter = ',', required = true)]
        slots: Vec<usize>,
        /// Bytes of one expert across its tensors, to report bytes as well as slots.
        #[arg(long)]
        expert_bytes: Option<u64>,
    },
    /// Choose the most used experts of each layer from a routing trace, for a pruning trial.
    /// Writes a keep list the engine applies at routing time (LLAMA_MOE_KEEP_FILE); no model file changes.
    ExpertKeep {
        /// Engine routing trace (LLAMA_MOE_TRACE): rank experts by how often, or how early, they are chosen.
        #[arg(long, value_name = "TRACE", required_unless_present = "saliency", conflicts_with = "saliency")]
        trace: Option<PathBuf>,
        /// Output of the engine's llama-moe-saliency tool: rank experts by router-weighted output norm.
        #[arg(long, value_name = "FILE")]
        saliency: Option<PathBuf>,
        /// Routed expert count per layer for this model.
        #[arg(long)]
        experts: usize,
        /// Experts selected per token.
        #[arg(long)]
        expert_used: usize,
        /// Share of each layer's experts to keep, above 0 and at most 1.
        #[arg(long, default_value_t = 0.5)]
        keep_fraction: f64,
        /// Bytes of one expert across its tensors, to report the kept pool size.
        #[arg(long)]
        expert_bytes: Option<u64>,
        /// Weigh a use by its place in the token's routing order instead of counting every use once.
        #[arg(long)]
        weigh_by_rank: bool,
        /// Where to write the keep list.
        #[arg(long, value_name = "FILE")]
        out: PathBuf,
    },
    /// Compare the same selected model through a direct local server and a separate gateway.
    /// This command sends actual inference requests; no server is started.
    Bench {
        #[arg(long)]
        direct: String,
        #[arg(long)]
        gateway: String,
        #[arg(long)]
        model: String,
        #[arg(long, default_value_t = 3)]
        runs: u8,
        #[arg(long, default_value_t = 1)]
        warmups: u8,
        #[arg(long, default_value_t = 64)]
        max_tokens: u16,
        /// Arithmetic sanity fixture or longer, throughput-oriented generation.
        #[arg(long, value_enum, default_value = "arithmetic")]
        workload: twarok::acceptance::BenchWorkload,
        /// Required reported completion-token depth for long-decode samples.
        #[arg(long, default_value_t = 128)]
        min_completion_tokens: u16,
        #[arg(long, default_value_t = 90)]
        generation_seconds: u16,
        #[arg(long, default_value_t = false)]
        streaming: bool,
        /// Model-specific chat-template reasoning level; left unset by default.
        #[arg(long, value_parser = ["low", "medium", "high", "xhigh"])]
        reasoning_strength: Option<String>,
        /// Fail if paired output differs or the single arithmetic answer is incorrect.
        #[arg(long, default_value_t = false)]
        require_correctness: bool,
        /// Reject long-decode receipts without sufficient token and text depth.
        #[arg(long, default_value_t = false)]
        require_min_tokens: bool,
        #[arg(long, default_value_t = false)]
        execute: bool,
    },
    /// Launch and test one explicitly selected local model, without touching live services.
    Smoke {
        #[arg(long, value_name = "PATH")]
        server: PathBuf,
        #[arg(long, value_name = "MODEL.GGUF")]
        model: PathBuf,
        #[arg(long)]
        model_id: String,
        #[arg(long, value_enum, default_value_t = BackendKind::Cpu)]
        backend: BackendKind,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value_t = 4096)]
        context_size: u32,
        #[arg(long, default_value_t = 2048)]
        max_model_mib: u64,
        #[arg(long, default_value_t = 120)]
        startup_seconds: u64,
        #[arg(long, default_value_t = 90)]
        generation_seconds: u16,
        #[arg(long, default_value_t = 1024)]
        gpu_headroom_mib: u64,
        #[arg(long, default_value_t = 2)]
        runs: u8,
        /// Arithmetic correctness fixture, or sustained output for RAM/VRAM A/B tests.
        #[arg(long, value_enum, default_value = "arithmetic")]
        workload: twarok::acceptance::BenchWorkload,
        /// Native maximum generated tokens; use 256-512 for long-decode.
        #[arg(long, default_value_t = 64)]
        max_tokens: u16,
        #[arg(long, default_value_t = 128)]
        min_completion_tokens: u16,
        #[arg(long, default_value_t = true)]
        streaming: bool,
        /// Require native GPU-layer log evidence or owned-process GPU allocation.
        #[arg(long, default_value_t = false)]
        require_gpu_evidence: bool,
        /// Opt-in SSD-mmap + VRAM-KV profile; checks headroom before loading any model.
        #[arg(long, value_enum, default_value = "standard")]
        memory_profile: twarok::memory_profile::MemoryProfile,
        #[arg(long)]
        execute: bool,
    },
    Probe {
        #[arg(long, value_name = "PATH")]
        server: PathBuf,
    },
    Check {
        #[arg(long, value_name = "PATH")]
        server: PathBuf,
        #[arg(long, value_name = "MODEL.GGUF")]
        model: PathBuf,
        #[arg(long, default_value_t = 8099)]
        backend_port: u16,
        #[arg(long, default_value_t = 4096)]
        context_size: u32,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long)]
        device: Option<String>,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        /// Read-only check of SSD-VRAM launch requirements; never loads a model.
        #[arg(long, value_enum, default_value = "standard")]
        memory_profile: twarok::memory_profile::MemoryProfile,
        /// Also check the conservative host RAM/commit budget for an owned smoke.
        #[arg(long, default_value_t = false)]
        for_smoke: bool,
    },
    /// Serve one GGUF with the backend, device, placement and profile chosen
    /// from the engine probe and the model headers; prints the decisions first.
    Run {
        #[arg(value_name = "MODEL.GGUF")]
        model: PathBuf,
        /// Engine binary; default: $TWAROK_SERVER, then llama-server beside twarok.
        #[arg(long, value_name = "PATH")]
        server: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1:8098")]
        listen: SocketAddr,
        #[arg(long, default_value_t = 8099)]
        backend_port: u16,
        #[arg(long, default_value_t = twarok::run::DEFAULT_CONTEXT)]
        context_size: u32,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value_t = 300)]
        startup_seconds: u64,
        /// Override the automatic profile (e.g. ssd-vram-tiered to page experts
        /// from the SSD when host RAM cannot hold them).
        #[arg(long, value_enum)]
        memory_profile: Option<twarok::memory_profile::MemoryProfile>,
        /// Cap the engine's host working set (MiB) so pages above it come back
        /// from the SSD on demand; VRAM and the NVMe are the resources to spend on
        /// a RAM-scarce desktop. On Windows a hot plan gets 4096 MiB (or available
        /// minus the floor) by default; pass a value to override, 0 to turn it off.
        /// Not enforced on other OSes.
        #[arg(long, value_name = "MIB")]
        host_ram_cap_mib: Option<u64>,
        /// Print the decisions and exit without loading the model.
        #[arg(long, default_value_t = false)]
        plan_only: bool,
        /// Optional path to persist/restore MoE expert heat scores for warm startup.
        #[arg(long, value_name = "FILE")]
        moe_heat_file: Option<PathBuf>,
        /// Share of MoE cache misses computed on the CPU concurrently (0.0..1.0).
        #[arg(long, value_name = "FRAC")]
        moe_cache_cpu_share: Option<f32>,
        /// Lookahead cold experts prefetched asynchronously per decode layer (0 disables).
        #[arg(long, value_name = "N")]
        moe_prefetch: Option<u32>,
        /// Opt-in cache-aware routing sacred top-J exact experts (0 disables).
        #[arg(long, value_name = "J")]
        moe_cache_route_j: Option<u32>,
        /// Candidate top-M window searched when --moe-cache-route-j is enabled.
        #[arg(long, value_name = "M")]
        moe_cache_route_m: Option<u32>,
        /// Comma-separated speculative decoding types (e.g. draft-mtp,ngram-mod).
        #[arg(long, value_name = "TYPES")]
        spec_type: Option<String>,
        /// Size each speculative draft from measured acceptance.
        #[arg(long, default_value_t = false)]
        spec_adaptive: bool,
        /// Auto-enable recommended prefetch + speculative decoding when native engine supports them.
        #[arg(long, default_value_t = false)]
        auto_tune: bool,
        /// Expert routing on machines that cannot hold every expert in memory: `exact` follows the
        /// model, `balanced` and `fast` prefer experts already loaded (faster, slightly different
        /// output). `--moe-cache-route-j` overrides it.
        #[arg(long, value_enum)]
        speed: Option<twarok::serving::SpeedMode>,
    },
    Managed {
        #[arg(long, value_name = "PATH")]
        server: PathBuf,
        #[arg(long, value_name = "MODEL.GGUF")]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8098")]
        listen: SocketAddr,
        #[arg(long, default_value_t = 8099)]
        backend_port: u16,
        #[arg(long, default_value_t = 4096)]
        context_size: u32,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long)]
        device: Option<String>,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        #[arg(long, default_value_t = 120)]
        startup_seconds: u64,
        /// Opt-in SSD-mmap + VRAM-KV profile; default launch remains unchanged.
        #[arg(long, value_enum, default_value = "standard")]
        memory_profile: twarok::memory_profile::MemoryProfile,
        /// Existing directory for the native persistent prompt-cache disk tier.
        #[arg(long, value_name = "DIR")]
        cache_disk: Option<PathBuf>,
        /// LRU limit of the disk tier in GiB; requires --cache-disk.
        #[arg(long, value_name = "GIB")]
        cache_disk_limit_gib: Option<u32>,
        /// Let the native server sleep after this many idle seconds.
        #[arg(long, value_name = "SECONDS")]
        sleep_idle_seconds: Option<u32>,
        /// Size each speculative draft from measured acceptance (native adaptive mode).
        #[arg(long, default_value_t = false)]
        spec_adaptive: bool,
        /// Native speculative decoding types, comma-separated (for example draft-mtp).
        #[arg(long, value_name = "TYPES")]
        spec_type: Option<String>,
        /// Extra sequences reserved for POST /v1/decision (3 or more).
        #[arg(long, value_name = "N")]
        decision_seqs: Option<u32>,
        /// Minimum chunk size, in tokens, for KV-shift prompt reuse.
        #[arg(long, value_name = "TOKENS")]
        cache_reuse: Option<u32>,
        /// Optional path to persist/restore MoE expert heat scores for warm startup.
        #[arg(long, value_name = "FILE")]
        moe_heat_file: Option<PathBuf>,
        /// Share of MoE cache misses computed on the CPU concurrently (0.0..1.0).
        #[arg(long, value_name = "FRAC")]
        moe_cache_cpu_share: Option<f32>,
        /// Lookahead cold experts prefetched asynchronously per decode layer (0 disables).
        #[arg(long, value_name = "N")]
        moe_prefetch: Option<u32>,
        /// Opt-in cache-aware routing sacred top-J exact experts.
        #[arg(long, value_name = "J")]
        moe_cache_route_j: Option<u32>,
        /// Candidate top-M window searched when --moe-cache-route-j is enabled.
        #[arg(long, value_name = "M")]
        moe_cache_route_m: Option<u32>,
    },
}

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
            let report = twarok::eval::run(twarok::eval::EvalOptions {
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
            let report = twarok::calibrate::probe_hardware_and_fit(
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
            let app = twarok::connect::ClientApp::parse(&target)?;
            let mut out = twarok::connect::render_snippets(app, &url, &model)?;
            if check {
                let verified =
                    twarok::connect::verify_live_endpoint(&url, &model, timeout_seconds).await?;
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
            let report = twarok::cache_curve::analyse(
                &trace,
                &twarok::cache_curve::Options {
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
            saliency,
            experts,
            expert_used,
            keep_fraction,
            expert_bytes,
            weigh_by_rank,
            out,
        } => {
            let options = twarok::expert_keep::Options {
                expert_count: experts,
                expert_used,
                keep_fraction,
                expert_bytes,
                weigh_by_rank,
            };
            let report = match (trace, saliency) {
                (_, Some(file)) => twarok::expert_keep::run_saliency(&file, &out, &options)?,
                (Some(file), None) => twarok::expert_keep::run(&file, &out, &options)?,
                (None, None) => anyhow::bail!("give --trace or --saliency"),
            };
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
            let report = probe::probe_server_binary(&server).await?;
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
            let mut report = probe::probe_server_binary(&server).await?.to_json();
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
            let fs_info = twarok::calibrate::detect_mount_fs(&model);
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
            let fit = twarok::calibrate::estimate_fit(
                &inspected,
                free_vram,
                host_available_mib.unwrap_or(0),
                context_size,
                fs_info.as_ref(),
            );
            plan.reasons.push(format!(
                "fit estimate: {} ({:.1}% in VRAM+Tier-2 RAM, ~{:.0} MB/tok SSD spill; {})",
                fit.regime, fit.estimated_resident_pct, fit.estimated_ssd_miss_mb_per_token, fit.guidance
            ));

            let caps = &report["capabilities"];
            let has_nextn = inspected["metadata"]
                .as_object()
                .is_some_and(|m| {
                    m.iter().any(|(k, v)| k.ends_with(".nextn_predict_layers") && v.as_u64().unwrap_or(0) > 0)
                });
            let disk_paged = fit.estimated_ssd_miss_mb_per_token > 50.0;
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
            let auto_route = auto_tune
                && plan.profile.native_moe_cache()
                && disk_paged
                && caps["moe_cache_route_j"] == true;
            let effective_route = twarok::serving::resolve_cache_route(
                moe_cache_route_j,
                moe_cache_route_m,
                speed,
                auto_route,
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
                plan.reasons.push("expert routing: exact (the model's own choices)".to_string());
            }
            if auto_tune {
                plan.reasons.push(format!(
                    "auto-tune: spec={:?} adaptive={} prefetch={:?} cache_route={:?}",
                    effective_spec_type, effective_spec_adaptive, effective_prefetch, effective_route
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
