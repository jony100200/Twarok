//! Rust first-run acceptance for an offline Twarok release.
//! Model inference is opt-in and uses the existing bundled smoke command.
use crate::release_bundle;
use anyhow::{bail, ensure, Context, Result};
use ring::digest::{Context as Sha, SHA256};
use serde_json::{json, Value};
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};
use zip::ZipArchive;

const MAX_ARCHIVE: u64 = 768 * 1024 * 1024;
const MAX_FILE: u64 = 512 * 1024 * 1024;
const PRINT_LIMIT: usize = 1000;
const OUTPUT_LIMIT: u64 = 1024 * 1024;
static STAGE_ID: AtomicU64 = AtomicU64::new(0);

fn digest_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 15) as usize] as char);
    }
    out
}

/// Explicit options for running the archive's own smoke command. Paths and
/// generated text must never be copied into the public first-run receipt.
#[derive(Clone, Debug)]
pub struct FirstTokenOptions {
    pub model: PathBuf,
    pub backend: String,
    pub device: Option<String>,
    pub gpu_layers: Option<u32>,
    pub max_model_mib: u64,
    pub model_timeout_seconds: u64,
}

fn run_smoke_executable(
    exe: &Path,
    root: &Path,
    bin: &Path,
    platform: &str,
    options: &FirstTokenOptions,
) -> Result<ProcessResult> {
    let suffix = if platform == "windows-x86_64" {
        ".exe"
    } else {
        ""
    };
    let mut command = isolated_command(exe, "smoke", root, bin, platform)?;
    command
        .arg("--server")
        .arg(bin.join(format!("llama-server{suffix}")))
        .arg("--model")
        .arg(&options.model)
        .args([
            "--model-id",
            "first-token-gate",
            "--backend",
            &options.backend,
            "--gpu-layers",
        ])
        .arg(
            options
                .gpu_layers
                .unwrap_or(if options.backend == "cpu" { 0 } else { 99 })
                .to_string(),
        )
        .args(["--context-size", "2048", "--max-model-mib"])
        .arg(options.max_model_mib.to_string())
        .args(["--runs", "1", "--execute"]);
    if let Some(device) = &options.device {
        command.arg("--device").arg(device);
    }
    if options.backend != "cpu" {
        command.arg("--require-gpu-evidence");
    }
    run_command(
        command,
        Duration::from_secs(options.model_timeout_seconds),
        OUTPUT_LIMIT as usize,
    )
}
fn copy_hash<R: Read, W: Write>(mut input: R, mut output: W, max: u64) -> Result<(String, u64)> {
    let mut hash = Sha::new(&SHA256);
    let mut total = 0_u64;
    let mut buffer = [0_u8; 65_536];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        total = total.checked_add(n as u64).context("length overflow")?;
        ensure!(total <= max, "release content exceeds size limit");
        output.write_all(&buffer[..n])?;
        hash.update(&buffer[..n]);
    }
    Ok((digest_hex(hash.finish().as_ref()), total))
}
fn target_platform() -> Result<&'static str> {
    match (env::consts::OS, env::consts::ARCH) {
        ("windows", "x86_64") => Ok("windows-x86_64"),
        ("linux", "x86_64") => Ok("linux-x86_64"),
        _ => bail!("first-run bootstrap supports only Windows/Linux x86_64"),
    }
}
struct Stage(PathBuf);
impl Stage {
    fn create() -> Result<Self> {
        for _ in 0..32 {
            let id = STAGE_ID.fetch_add(1, Ordering::Relaxed);
            let path =
                env::temp_dir().join(format!("twarok-bootstrap-{}-{id}", std::process::id()));
            #[cfg(unix)]
            let result = {
                use std::os::unix::fs::DirBuilderExt;
                let mut builder = fs::DirBuilder::new();
                builder.mode(0o700);
                builder.create(&path)
            };
            #[cfg(not(unix))]
            let result = fs::create_dir(&path);
            match result {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
                Err(e) => return Err(e).context("cannot reserve private bootstrap directory"),
            }
        }
        bail!("bootstrap directory collisions")
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Extract only members already accepted by the same Rust release verifier.
/// Recheck SHA256 *during* the copy to reject in-place archive modification.
fn extract_verified<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    manifest: &Value,
    stage: &Stage,
) -> Result<()> {
    let files = manifest["files"]
        .as_array()
        .context("verified file list missing")?;
    let expected = files
        .iter()
        .map(|row| -> Result<(String, (u64, String))> {
            Ok((
                row["path"]
                    .as_str()
                    .context("invalid member path")?
                    .to_owned(),
                (
                    row["bytes"].as_u64().context("invalid size")?,
                    row["sha256"].as_str().context("invalid SHA256")?.to_owned(),
                ),
            ))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
    fs::create_dir(stage.0.join("bin"))?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let name = entry.name()?.into_owned();
        let allowed = name == "MANIFEST.json"
            || name == "README.txt"
            || (name.starts_with("bin/")
                && name.split('/').count() == 2
                && name
                    .split('/')
                    .all(|segment| !segment.is_empty() && segment != "." && segment != ".."));
        ensure!(
            allowed && entry.enclosed_name().is_some(),
            "unsafe bootstrap member"
        );
        let destination = stage.0.join(&name);
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&destination)?;
        let cap = if name == "MANIFEST.json" {
            4 * 1024 * 1024
        } else {
            MAX_FILE
        };
        let (sha, bytes) = copy_hash(&mut entry, &mut output, cap)?;
        output.sync_all()?;
        if name == "MANIFEST.json" {
            ensure!(bytes <= 4 * 1024 * 1024, "oversized bootstrap manifest");
        } else {
            let (length, hash) = expected.get(&name).context("unlisted bootstrap member")?;
            ensure!(
                bytes == *length && sha == *hash,
                "bootstrap ZIP changed while extracted"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(
                &destination,
                fs::Permissions::from_mode(if name.starts_with("bin/") {
                    0o755
                } else {
                    0o644
                }),
            )?;
        }
    }
    Ok(())
}
struct Captured {
    text: String,
    excessive: bool,
}
fn capture<R: Read>(mut input: R, shown_limit: usize) -> Result<Captured> {
    let mut shown = Vec::with_capacity(shown_limit.min(OUTPUT_LIMIT as usize));
    let mut size = 0_u64;
    let mut buffer = [0_u8; 4096];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        size = size.saturating_add(n as u64);
        if shown.len() < shown_limit {
            shown.extend_from_slice(&buffer[..n.min(shown_limit - shown.len())]);
        }
    }
    Ok(Captured {
        text: String::from_utf8_lossy(&shown).into_owned(),
        excessive: size > OUTPUT_LIMIT,
    })
}
#[derive(Debug)]
struct ProcessResult {
    code: i32,
    stdout: String,
    stderr: String,
}

/// Owns an entire bootstrap subprocess tree, not just its root PID.
/// Windows: suspended-create Job Object assignment before the first instruction.
/// Unix: spawn-time isolated process group and group-wide SIGKILL.
/// This guard never adopts or stops an unrelated process.
struct OwnedChild {
    child: std::process::Child,
    #[cfg(windows)]
    job: Option<subc_jobobject::JobObject>,
    #[cfg(unix)]
    pgid: i32,
    stopped: bool,
}
#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, signal: i32) -> i32;
}
impl OwnedChild {
    fn spawn(mut command: Command) -> Result<Self> {
        #[cfg(windows)]
        {
            // Job membership must precede all child execution. A post-spawn
            // AssignProcessToJobObject has a real grandchild-escape race.
            let contained = subc_jobobject::spawn_contained(&mut command)
                .context("cannot contain bootstrap process in a Windows Job Object")?;
            Ok(Self {
                child: contained.child,
                job: Some(contained.job),
                stopped: false,
            })
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
            let child = command
                .spawn()
                .context("cannot launch isolated bootstrap process group")?;
            let pgid = i32::try_from(child.id()).context("bootstrap child PID overflow")?;
            ensure!(pgid > 1, "invalid bootstrap process group");
            Ok(Self {
                child,
                pgid,
                stopped: false,
            })
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = command;
            bail!("owned bootstrap process containment unsupported on this platform")
        }
    }

    fn stop_tree(&mut self) -> Result<()> {
        if self.stopped {
            return Ok(());
        }
        self.stopped = true;
        #[cfg(windows)]
        {
            // KILL_ON_JOB_CLOSE terminates job members, including grandchildren.
            // The owned child is then always reaped via wait().
            drop(self.job.take());
        }
        #[cfg(unix)]
        {
            // The group is created by CommandExt::process_group(0), never by
            // adopting another process. ESRCH means all members already exited.
            let result = unsafe { kill(-self.pgid, 9) };
            if result != 0 {
                let error = std::io::Error::last_os_error();
                if error.raw_os_error() != Some(3) {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return Err(error).context("cannot terminate bootstrap process group");
                }
            }
        }
        let _ = self.child.kill();
        self.child
            .wait()
            .context("cannot reap owned bootstrap child")?;
        Ok(())
    }
}
impl Drop for OwnedChild {
    fn drop(&mut self) {
        let _ = self.stop_tree();
    }
}
fn isolated_command(
    executable: &Path,
    argument: &str,
    root: &Path,
    bin: &Path,
    platform: &str,
) -> Result<Command> {
    ensure!(
        executable.is_absolute(),
        "bootstrap executable must be an absolute path"
    );
    let mut command = Command::new(executable);
    command
        .arg(argument)
        .current_dir(root)
        .env_clear()
        .stdin(Stdio::null());
    match platform {
        "windows-x86_64" => {
            let win_root = env::var_os("SystemRoot")
                .or_else(|| env::var_os("WINDIR"))
                .context("Windows system directory unavailable")?;
            let win_dir = PathBuf::from(win_root);
            let sys_dir = win_dir.join("System32");
            let path = env::join_paths([bin, sys_dir.as_path(), win_dir.as_path()])?;
            command
                .env("SystemRoot", &win_dir)
                .env("WINDIR", &win_dir)
                .env("PATH", path)
                .env("TEMP", root)
                .env("TMP", root);
        }
        "linux-x86_64" => {
            command
                .env("PATH", "/usr/bin:/bin")
                .env("LD_LIBRARY_PATH", bin)
                .env("LANG", "C");
        }
        _ => bail!("unsupported bootstrap target"),
    }
    Ok(command)
}
fn run_executable(
    exe: &Path,
    arg: &str,
    root: &Path,
    bin: &Path,
    platform: &str,
    timeout: Duration,
) -> Result<ProcessResult> {
    let command = isolated_command(exe, arg, root, bin, platform)?;
    run_command(command, timeout, PRINT_LIMIT)
}

fn run_command(
    mut command: Command,
    timeout: Duration,
    shown_limit: usize,
) -> Result<ProcessResult> {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut owner = OwnedChild::spawn(command)
        .context("bootstrap executable could not start with process-tree containment")?;
    let stdout = owner.child.stdout.take().context("missing stdout")?;
    let stderr = owner.child.stderr.take().context("missing stderr")?;
    let stdout_reader = thread::spawn(move || capture(stdout, shown_limit));
    let stderr_reader = thread::spawn(move || capture(stderr, PRINT_LIMIT));
    let started = Instant::now();
    let status = loop {
        match owner.child.try_wait() {
            Ok(Some(s)) => break Ok(s),
            Ok(None) if started.elapsed() < timeout => thread::sleep(Duration::from_millis(20)),
            Ok(None) => {
                break Err(anyhow::anyhow!("bootstrap child exceeded timeout"));
            }
            Err(e) => {
                break Err(e.into());
            }
        }
    };
    // Shut down the whole owned group BEFORE joining pipes: a grandchild may
    // inherit stdout/stderr and otherwise keep a reader blocked indefinitely.
    let stopped = owner.stop_tree();
    let stdout = stdout_reader
        .join()
        .map_err(|_| anyhow::anyhow!("stdout reader panicked"))??;
    let stderr = stderr_reader
        .join()
        .map_err(|_| anyhow::anyhow!("stderr reader panicked"))??;
    stopped?;
    let status = status?;
    ensure!(
        !stdout.excessive && !stderr.excessive,
        "bootstrap output too large"
    );
    Ok(ProcessResult {
        code: status.code().unwrap_or(-1),
        stdout: stdout.text,
        stderr: stderr.text,
    })
}
fn seconds(start: Instant) -> f64 {
    (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0
}
/// Entry point: does not start any process until an archive has passed
/// integrity, target-platform and bounded-extraction checks.
pub fn bootstrap(archive: &Path, timeout_seconds: u64) -> Value {
    with_runner(archive, timeout_seconds, run_executable)
}
pub fn bootstrap_with_model(
    archive: &Path,
    timeout_seconds: u64,
    options: FirstTokenOptions,
) -> Value {
    with_runners(
        archive,
        timeout_seconds,
        Some(options),
        run_executable,
        run_smoke_executable,
    )
}
fn with_runner<F>(archive: &Path, timeout_seconds: u64, runner: F) -> Value
where
    F: Fn(&Path, &str, &Path, &Path, &str, Duration) -> Result<ProcessResult>,
{
    with_runners(archive, timeout_seconds, None, runner, run_smoke_executable)
}
fn with_runners<F, G>(
    archive: &Path,
    timeout_seconds: u64,
    mut options: Option<FirstTokenOptions>,
    runner: F,
    smoke_runner: G,
) -> Value
where
    F: Fn(&Path, &str, &Path, &Path, &str, Duration) -> Result<ProcessResult>,
    G: Fn(&Path, &Path, &Path, &str, &FirstTokenOptions) -> Result<ProcessResult>,
{
    let began = Instant::now();
    let name = archive
        .file_name()
        .and_then(|x| x.to_str())
        .unwrap_or("<invalid>");
    let mut report = json!({
        "schema":"twarok.bootstrap_acceptance.v1","archive":name,
        "archive_sha256":null,"platform":null,"variant":null,"revision":null,
        "model_free":options.is_none(),"first_token_verified":false,
        "steps":[],"verdict":"FAIL",
    });
    let result = (|| -> Result<()> {
        ensure!(
            (1..=120).contains(&timeout_seconds),
            "bootstrap timeout must be in 1..=120 seconds"
        );
        let model_bytes = if let Some(gate) = options.as_mut() {
            if gate.model.is_relative() {
                gate.model = env::current_dir()
                    .context("cannot resolve selected model location")?
                    .join(&gate.model);
            }
            ensure!(
                (1..=1800).contains(&gate.model_timeout_seconds),
                "model timeout must be in 1..=1800 seconds"
            );
            ensure!(
                matches!(gate.backend.as_str(), "cpu" | "vulkan" | "sycl" | "cuda"),
                "invalid model backend"
            );
            ensure!(
                (1..=65_536).contains(&gate.max_model_mib),
                "invalid model size budget"
            );
            let meta = fs::symlink_metadata(&gate.model)
                .context("cannot inspect explicitly selected model")?;
            ensure!(meta.file_type().is_file(), "model must be a regular file");
            ensure!(meta.len() > 0, "model must not be empty");
            ensure!(
                meta.len() <= gate.max_model_mib * 1024 * 1024,
                "model exceeds explicit first-token size budget"
            );
            // Reuse the bounded GGUF header parser before any bundled binary
            // runs. A nonempty file (or a tokenizer-only GGUF) is not a model.
            let inspected = crate::gguf::inspect(&gate.model)
                .context("selected model failed GGUF header validation")?;
            ensure!(
                inspected["tensor_count"]
                    .as_u64()
                    .is_some_and(|count| count > 0),
                "selected model GGUF has no tensors"
            );
            ensure!(
                inspected["metadata"]["general.architecture"]
                    .as_str()
                    .is_some_and(|architecture| !architecture.is_empty()),
                "selected model GGUF has no architecture"
            );
            Some(meta.len())
        } else {
            None
        };
        let metadata = fs::symlink_metadata(archive)?;
        ensure!(
            metadata.file_type().is_file() && metadata.len() <= MAX_ARCHIVE,
            "archive must be a bounded regular file"
        );
        let mut input = File::open(archive)?;
        let (sha, count) = copy_hash(&mut input, std::io::sink(), MAX_ARCHIVE)?;
        ensure!(count == metadata.len(), "archive changed while hashed");
        input.seek(SeekFrom::Start(0))?;
        let mut zip = ZipArchive::new(input)?;
        let manifest = release_bundle::verify_archive(&mut zip)?;
        let platform = target_platform()?;
        ensure!(
            manifest["platform"] == platform,
            "archive platform differs from current host"
        );
        if let Some(gate) = options.as_ref() {
            if gate.backend != "cpu" {
                ensure!(
                    manifest["variant"] == gate.backend,
                    "GPU backend does not match the packaged engine variant"
                );
            }
        }
        report["archive_sha256"] = json!(sha);
        report["platform"] = json!(platform);
        report["variant"] = manifest["variant"].clone();
        report["revision"] = manifest["source_revision"].clone();
        let stage = Stage::create()?;
        extract_verified(&mut zip, &manifest, &stage)?;
        let bin = stage.0.join("bin");
        let suffix = if platform == "windows-x86_64" {
            ".exe"
        } else {
            ""
        };
        for (label, exe, arg) in [
            ("host_help", bin.join(format!("twarok{suffix}")), "--help"),
            (
                "engine_version",
                bin.join(format!("llama-server{suffix}")),
                "--version",
            ),
        ] {
            ensure!(exe.is_file(), "bootstrap release executable missing");
            let began_step = Instant::now();
            match runner(
                &exe,
                arg,
                &stage.0,
                &bin,
                platform,
                Duration::from_secs(timeout_seconds),
            ) {
                Ok(output) => {
                    let nonempty =
                        !output.stdout.trim().is_empty() || !output.stderr.trim().is_empty();
                    report["steps"].as_array_mut().expect("known receipt").push(json!({
                        "step":label,"status":if output.code == 0 && nonempty { "PASS" } else { "FAIL" },
                        "seconds":seconds(began_step),"exit_code":output.code,
                        "stdout":output.stdout,"stderr":output.stderr
                    }));
                    ensure!(output.code == 0, "{label} exit code {}", output.code);
                    ensure!(nonempty, "{label} produced no version/help output");
                }
                Err(error) => {
                    report["steps"]
                        .as_array_mut()
                        .expect("known receipt")
                        .push(json!({
                            "step":label,"status":"FAIL","seconds":seconds(began_step)
                        }));
                    return Err(error).context(format!("{label} failed"));
                }
            }
        }
        if let Some(gate) = options.as_ref() {
            let began_step = Instant::now();
            let mut step = json!({"step":"first_token", "status":"FAIL", "backend":gate.backend});
            let result = (|| -> Result<Value> {
                let exe = bin.join(format!("twarok{suffix}"));
                let output = smoke_runner(&exe, &stage.0, &bin, platform, gate)
                    .context("owned first-token smoke failed")?;
                step["exit_code"] = json!(output.code);
                ensure!(output.code == 0, "first-token smoke exited unsuccessfully");
                let smoke: Value = serde_json::from_str(&output.stdout)
                    .context("first-token smoke did not produce valid bounded JSON")?;
                validate_first_token_smoke(
                    &smoke,
                    &gate.backend,
                    model_bytes.context("missing selected model size")?,
                )
            })();
            step["seconds"] = json!(seconds(began_step));
            match result {
                Ok(summary) => {
                    step["status"] = json!("PASS");
                    step["smoke"] = summary;
                    report["first_token_verified"] = json!(true);
                }
                Err(error) => {
                    report["steps"]
                        .as_array_mut()
                        .expect("known receipt")
                        .push(step);
                    return Err(error);
                }
            }
            report["steps"]
                .as_array_mut()
                .expect("known receipt")
                .push(step);
        }
        report["verdict"] = json!("PASS");
        report["note"] = if options.is_some() {
            json!("Archive bootstrap and owned bundled smoke passed strict first-token checks. Fresh-machine, build provenance and independent hardware acceptance remain separate.")
        } else {
            json!("Model-free archive integrity and bootstrap only. Not fresh-machine, first-token, or GPU acceptance.")
        };
        Ok(())
    })();
    if let Err(error) = result {
        report["error"] = json!(format!("{error:#}"));
        report["note"] = if options.is_some() {
            json!("Release acceptance failed. An explicitly selected model may have been launched; the owned process tree was terminated.")
        } else {
            json!("Bootstrap failed. No model loaded. Inspect bundled native runtime dependencies.")
        };
    }
    report["elapsed_seconds"] = json!(seconds(began));
    report
}
/// Strict path-free validation for the existing Rust smoke --execute output.
/// The release wrapper must use this on its owned smoke subprocess stdout.
/// Validating arbitrary JSON alone cannot establish model/GPU provenance.
pub fn validate_first_token_smoke(
    smoke: &Value,
    backend: &str,
    expected_model_bytes: u64,
) -> Result<Value> {
    ensure!(
        matches!(backend, "cpu" | "vulkan" | "sycl" | "cuda"),
        "release gate backend must be cpu, vulkan, sycl or cuda"
    );
    ensure!(expected_model_bytes > 0, "release model must not be empty");
    ensure!(
        smoke["schema"] == "twarok.managed_smoke.v1",
        "first-token receipt has an unexpected schema"
    );
    ensure!(smoke["backend_kind"] == backend, "smoke backend mismatch");
    ensure!(
        smoke["model_bytes"].as_u64() == Some(expected_model_bytes),
        "smoke model size does not match the selected file"
    );
    ensure!(
        smoke["startup_ms"]
            .as_f64()
            .is_some_and(|ms| ms.is_finite() && ms > 0.0),
        "smoke startup duration absent or invalid"
    );
    ensure!(
        smoke["native_process_stopped"] == true,
        "smoke native process cleanup was not confirmed"
    );
    // Reuse Twarok's canonical direct/gateway arithmetic correctness contract:
    // matching two wrong answers is not a first-token acceptance.
    crate::acceptance::enforce_correctness(smoke)?;
    let offload = smoke["native_gpu_offload"]["positive_gpu_offload_reported"] == true;
    let allocation = smoke["gpu_process_memory"]["positive_gpu_allocation_measured"] == true;
    if backend != "cpu" {
        ensure!(
            offload || allocation,
            "first-token smoke has no positive GPU evidence"
        );
    }
    Ok(json!({
        "schema":"twarok.managed_smoke.v1",
        "backend_kind":backend,
        "model_bytes":expected_model_bytes,
        "startup_ms":smoke["startup_ms"],
        "all_output_pairs_match":true,
        "arithmetic_fixture_correct":true,
        "positive_gpu_offload_reported":offload,
        "positive_gpu_allocation_measured":allocation,
        "native_process_stopped":true,
        "note":"Strict structural acceptance of an owned smoke receipt; model execution and GPU provenance require the owned runner."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::release_bundle::BuildRequest;
    use std::process::Command;

    fn successful_smoke() -> Value {
        json!({
            "schema":"twarok.managed_smoke.v1",
            "workload":"arithmetic",
            "backend_kind":"cpu",
            "model_bytes":8192,
            "startup_ms":15.0,
            "all_output_pairs_match":true,
            "arithmetic_fixture":{"all_correct":true},
            "native_process_stopped":true,
            "native_gpu_offload":{"positive_gpu_offload_reported":false},
            "gpu_process_memory":{"positive_gpu_allocation_measured":false},
            "model_path":"SHOULD_NEVER_LEAK",
            "samples":[{"content":"SHOULD_NEVER_LEAK"}]
        })
    }

    #[test]
    fn accepted_cpu_smoke_summary_is_strict_and_redacted() {
        let smoke = successful_smoke();
        let result = validate_first_token_smoke(&smoke, "cpu", 8192).unwrap();
        assert_eq!(result["all_output_pairs_match"], true);
        assert_eq!(result["arithmetic_fixture_correct"], true);
        assert_eq!(result["native_process_stopped"], true);
        assert!(!result.to_string().contains("SHOULD_NEVER_LEAK"));
    }

    #[test]
    fn gpu_acceptance_needs_positive_observed_evidence() {
        let mut smoke = successful_smoke();
        smoke["backend_kind"] = json!("sycl");
        assert!(validate_first_token_smoke(&smoke, "sycl", 8192).is_err());
        smoke["native_gpu_offload"]["positive_gpu_offload_reported"] = json!(true);
        assert!(validate_first_token_smoke(&smoke, "sycl", 8192).is_ok());
        smoke["native_gpu_offload"]["positive_gpu_offload_reported"] = json!(false);
        smoke["gpu_process_memory"]["positive_gpu_allocation_measured"] = json!(true);
        assert!(validate_first_token_smoke(&smoke, "sycl", 8192).is_ok());
    }

    #[test]
    fn first_token_rejects_mismatch_wrong_answer_and_unstopped_server() {
        let mut smoke = successful_smoke();
        smoke["all_output_pairs_match"] = json!(false);
        assert!(validate_first_token_smoke(&smoke, "cpu", 8192).is_err());
        smoke["all_output_pairs_match"] = json!(true);
        smoke["arithmetic_fixture"]["all_correct"] = json!(false);
        assert!(validate_first_token_smoke(&smoke, "cpu", 8192).is_err());
        smoke["arithmetic_fixture"]["all_correct"] = json!(true);
        smoke["native_process_stopped"] = json!(false);
        assert!(validate_first_token_smoke(&smoke, "cpu", 8192).is_err());
    }

    #[test]
    fn first_token_rejects_forged_schema_backend_model_size_and_timing() {
        let mut smoke = successful_smoke();
        assert!(validate_first_token_smoke(&smoke, "cpu", 9000).is_err());
        assert!(validate_first_token_smoke(&smoke, "cuda", 8192).is_err());
        assert!(validate_first_token_smoke(&smoke, "auto", 8192).is_err());
        smoke["schema"] = json!("not_a_managed_smoke");
        assert!(validate_first_token_smoke(&smoke, "cpu", 8192).is_err());
        smoke["schema"] = json!("twarok.managed_smoke.v1");
        smoke["startup_ms"] = json!(-1.0);
        assert!(validate_first_token_smoke(&smoke, "cpu", 8192).is_err());
        smoke["startup_ms"] = json!(null);
        assert!(validate_first_token_smoke(&smoke, "cpu", 8192).is_err());
    }

    fn fixture(label: &str) -> (PathBuf, PathBuf) {
        let root = env::temp_dir().join(format!("twarok-firstrun-{label}-{}", std::process::id()));
        assert!(!root.exists(), "test temp directory already exists");
        fs::create_dir_all(root.join("native")).unwrap();
        fs::write(root.join("twarok.exe"), b"MZ-HOST").unwrap();
        fs::write(root.join("native/llama-server.exe"), b"MZ-SERVER").unwrap();
        fs::write(root.join("native/ggml.dll"), b"MZ-GGML").unwrap();
        assert!(Command::new("git")
            .arg("init")
            .arg("-q")
            .arg(&root)
            .status()
            .unwrap()
            .success());
        assert!(Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["add", "--all"])
            .status()
            .unwrap()
            .success());
        assert!(Command::new("git")
            .arg("-C")
            .arg(&root)
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                "fixture"
            ])
            .status()
            .unwrap()
            .success());
        let req = BuildRequest {
            root: root.clone(),
            host: root.join("twarok.exe"),
            native_dir: root.join("native"),
            output_dir: root.join("out"),
            platform: "windows-x86_64".into(),
            variant: "cpu".into(),
            runtime_dirs: vec![],
            runtime_libs: vec![],
        };
        let result = release_bundle::build(&req).unwrap();
        let archive = PathBuf::from(result["archive"].as_str().unwrap());
        (root, archive)
    }
    #[test]
    fn rejects_bad_timeout_without_touching_archive() {
        let report = with_runner(Path::new("absent.zip"), 0, |_, _, _, _, _, _| {
            panic!("not run")
        });
        assert_eq!(report["verdict"], "FAIL");
        assert_eq!(report["steps"].as_array().unwrap().len(), 0);
    }
    #[test]
    fn host_mismatch_and_corrupt_zip_never_spawn() {
        let (root, zip) = fixture("mismatch");
        let receipt = with_runner(&zip, 20, |_, _, _, _, _, _| {
            if cfg!(windows) {
                Ok(ProcessResult {
                    code: 0,
                    stdout: "ok".into(),
                    stderr: String::new(),
                })
            } else {
                panic!("wrong OS must not launch");
            }
        });
        assert_eq!(
            receipt["verdict"],
            if cfg!(windows) { "PASS" } else { "FAIL" }
        );
        fs::write(&zip, b"corrupt").unwrap();
        let bad = with_runner(&zip, 20, |_, _, _, _, _, _| {
            panic!("corrupt ZIP must not launch")
        });
        assert_eq!(bad["verdict"], "FAIL");
        assert!(bad["steps"].as_array().unwrap().is_empty());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn valid_archive_two_steps_and_fail_closed_result() {
        let (root, zip) = fixture("steps");
        let receipt = with_runner(&zip, 20, |exe, arg, stage, bin, platform, _| {
            assert!(stage.join("README.txt").exists());
            assert!(bin.join("ggml.dll").exists());
            assert_eq!(platform, "windows-x86_64");
            assert!(exe.is_file());
            assert!(matches!(arg, "--help" | "--version"));
            Ok(ProcessResult {
                code: 0,
                stdout: "usage/version".into(),
                stderr: String::new(),
            })
        });
        if cfg!(windows) {
            assert_eq!(receipt["verdict"], "PASS", "{receipt}");
            assert_eq!(receipt["steps"].as_array().unwrap().len(), 2);
            assert_eq!(receipt["first_token_verified"], false);
            assert_eq!(receipt["model_free"], true);
            let fail = with_runner(&zip, 20, |_, _, _, _, _, _| {
                Ok(ProcessResult {
                    code: 11,
                    stdout: String::new(),
                    stderr: "bad DLL".into(),
                })
            });
            assert_eq!(fail["verdict"], "FAIL");
            assert_eq!(fail["steps"][0]["exit_code"], 11);
        }
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn no_parent_environment_is_inherited() {
        let stage = Stage::create().unwrap();
        let bin = stage.0.join("bin");
        let exe = bin.join("twarok.exe");
        if cfg!(windows) {
            let command =
                isolated_command(&exe, "--help", &stage.0, &bin, "windows-x86_64").unwrap();
            let vars = command
                .get_envs()
                .map(|(k, _)| k.to_string_lossy().to_uppercase())
                .collect::<Vec<_>>();
            assert!(!vars.contains(&"ONEAPI_ROOT".into()));
            assert!(!vars.contains(&"AWS_SECRET_ACCESS_KEY".into()));
        }
    }
}
