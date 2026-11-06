//! Rust model-free first-run bootstrap for an offline Twarok release.
//! The model/GPU first-token gate remains the existing explicit smoke command.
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
fn capture<R: Read>(mut input: R) -> Result<Captured> {
    let mut shown = Vec::with_capacity(PRINT_LIMIT);
    let mut size = 0_u64;
    let mut buffer = [0_u8; 4096];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        size = size.saturating_add(n as u64);
        if shown.len() < PRINT_LIMIT {
            shown.extend_from_slice(&buffer[..n.min(PRINT_LIMIT - shown.len())]);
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
    let mut command = isolated_command(exe, arg, root, bin, platform)?;
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .context("bootstrap executable cannot start")?;
    let stdout = child.stdout.take().context("missing stdout")?;
    let stderr = child.stderr.take().context("missing stderr")?;
    let stdout_reader = thread::spawn(move || capture(stdout));
    let stderr_reader = thread::spawn(move || capture(stderr));
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Ok(s),
            Ok(None) if started.elapsed() < timeout => thread::sleep(Duration::from_millis(20)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(anyhow::anyhow!("bootstrap child exceeded timeout"));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(e.into());
            }
        }
    };
    let stdout = stdout_reader
        .join()
        .map_err(|_| anyhow::anyhow!("stdout reader panicked"))??;
    let stderr = stderr_reader
        .join()
        .map_err(|_| anyhow::anyhow!("stderr reader panicked"))??;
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
fn with_runner<F>(archive: &Path, timeout_seconds: u64, runner: F) -> Value
where
    F: Fn(&Path, &str, &Path, &Path, &str, Duration) -> Result<ProcessResult>,
{
    let began = Instant::now();
    let name = archive
        .file_name()
        .and_then(|x| x.to_str())
        .unwrap_or("<invalid>");
    let mut report = json!({
        "schema":"twarok.bootstrap_acceptance.v1","archive":name,
        "archive_sha256":null,"platform":null,"variant":null,"revision":null,
        "model_free":true,"first_token_verified":false,
        "steps":[],"verdict":"FAIL",
    });
    let result = (|| -> Result<()> {
        ensure!(
            (1..=120).contains(&timeout_seconds),
            "bootstrap timeout must be in 1..=120 seconds"
        );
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
        report["verdict"] = json!("PASS");
        report["note"] = json!("Model-free archive integrity and bootstrap only. Not fresh-machine, first-token, or GPU acceptance.");
        Ok(())
    })();
    if let Err(error) = result {
        report["error"] = json!(format!("{error:#}"));
        report["note"] = json!(
            "Bootstrap failed. No model loaded. Inspect bundled native runtime dependencies."
        );
    }
    report["elapsed_seconds"] = json!(seconds(began));
    report
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::release_bundle::BuildRequest;
    use std::process::Command;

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
