//! Command-line argument definitions; execution remains in the entry point.
use clap::{Parser, Subcommand};
use std::{net::SocketAddr, path::PathBuf};
use twarok::native_backend_probe::BackendKind;

#[derive(Parser)]
#[command(
    name = "twarok",
    about = "Standalone Rust transport for local inference"
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Subcommand)]
pub(crate) enum Command {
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
    /// Execute one bounded trellis-coded linear layer on CPU (not full model inference).
    TrellisLinear {
        #[arg(value_name = "MODEL.GGUF")]
        model: PathBuf,
        #[arg(long)]
        weight: String,
        /// JSON array of finite input values (maximum 1 MiB).
        #[arg(long, value_name = "FILE")]
        input: PathBuf,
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
    /// Select an expert policy from caller-supplied paired measurements (offline).
    ExpertTune {
        #[arg(value_name = "EVIDENCE")]
        evidence: PathBuf,
        /// Create a new reusable evidence profile only for a qualified winner.
        #[arg(long, value_name = "FILE")]
        save_profile: Option<PathBuf>,
    },
    /// Run three paired real-model trials with exact routing on an explicitly selected GPU.
    /// Reports provisional measurements only; never saves or applies a tuned profile.
    ExpertSweep {
        #[arg(long)]
        server: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long, value_enum)]
        backend: BackendKind,
        #[arg(long)]
        device: String,
        #[arg(long, default_value_t = 99)]
        gpu_layers: u32,
        #[arg(long, default_value_t = 1024)]
        context_size: u32,
        #[arg(long)]
        max_model_mib: u64,
        #[arg(long, default_value_t = 16384)]
        share_q16: u32,
        /// Keep zero on Windows: the current native RAM arena is unavailable.
        #[arg(long, default_value_t = 0)]
        prefetch: u32,
        #[arg(long, default_value_t = 180)]
        startup_seconds: u64,
        #[arg(long, default_value_t = 90)]
        generation_seconds: u16,
        #[arg(long, default_value_t = 2048)]
        gpu_headroom_mib: u64,
        #[arg(long)]
        host_limit_mib: u64,
        #[arg(long)]
        device_limit_mib: u64,
        #[arg(long)]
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
        #[arg(long, value_name = "TRACE")]
        trace: PathBuf,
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
        /// Enable supported speculative decoding; exact expert routing remains the default.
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
