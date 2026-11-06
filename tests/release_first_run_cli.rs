//! Black-box R3D bootstrap acceptance using ONLY Rust-built fake programs.
//! No model is loaded and no inference server is started.
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};
use twarok::release_bundle::{self, BuildRequest};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Root(PathBuf);
impl Drop for Root {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn git(root: &Path, args: &[&str]) {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .unwrap();
    assert!(output.status.success(), "git fixture failed");
}
fn fixture(server_code: &str) -> (Root, PathBuf) {
    let root = std::env::temp_dir().join(format!(
        "twarok-first-run-cli-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    assert!(!root.exists(), "refusing to replace existing test fixture");
    fs::create_dir_all(root.join("native")).unwrap();
    let suffix = std::env::consts::EXE_SUFFIX;
    let host = root.join(format!("twarok{suffix}"));
    let server = root.join("native").join(format!("llama-server{suffix}"));
    fs::copy(env!("CARGO_BIN_EXE_twarok"), &host).unwrap();
    let source = root.join("fixture_server.rs");
    fs::write(&source, server_code).unwrap();
    let output = Command::new("rustc")
        .args(["-C", "opt-level=0", "--edition=2021"])
        .arg(&source)
        .arg("-o")
        .arg(&server)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "Rust mock engine compile failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    fs::write(
        root.join("native").join(if cfg!(windows) {
            "ggml.dll"
        } else {
            "libggml-cpu.so.0"
        }),
        b"FAKE_LIBRARY",
    )
    .unwrap();
    git(&root, &["init", "-q"]);
    git(&root, &["add", "--all"]);
    git(
        &root,
        &[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "test",
        ],
    );
    let request = BuildRequest {
        root: root.clone(),
        host,
        native_dir: root.join("native"),
        output_dir: root.join("out"),
        platform: if cfg!(windows) {
            "windows-x86_64"
        } else {
            "linux-x86_64"
        }
        .into(),
        variant: "cpu".into(),
        runtime_dirs: vec![],
        runtime_libs: vec![],
    };
    let result = release_bundle::build(&request).unwrap();
    let archive = PathBuf::from(result["archive"].as_str().unwrap());
    (Root(root), archive)
}
const GOOD_SERVER: &str = r#"
fn main() {
    let arg=std::env::args().nth(1).unwrap_or_default();
    if arg!="--version" { std::process::exit(10); }
    if std::env::var_os("ONEAPI_ROOT").is_some()
        || std::env::var_os("AWS_SECRET_ACCESS_KEY").is_some() {
        eprintln!("SECRET_ENV_INHERITED");
        std::process::exit(31);
    }
    println!("mock native server --version (not a real engine)");
}
"#;
#[test]
fn first_run_cli_executes_exactly_two_sanitised_commands() {
    let (_root, archive) = fixture(GOOD_SERVER);
    let started = Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("release-first-run")
        .arg(&archive)
        .env("ONEAPI_ROOT", "MUST_NOT_LEAK")
        .env("AWS_SECRET_ACCESS_KEY", "MUST_NOT_LEAK")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["verdict"], "PASS", "{receipt}");
    assert_eq!(receipt["schema"], "twarok.bootstrap_acceptance.v1");
    assert_eq!(receipt["model_free"], true);
    assert_eq!(receipt["first_token_verified"], false);
    assert_eq!(receipt["steps"].as_array().unwrap().len(), 2);
    assert_eq!(receipt["steps"][0]["step"], "host_help");
    assert_eq!(receipt["steps"][1]["step"], "engine_version");
    assert_eq!(receipt["steps"][1]["status"], "PASS");
    assert!(receipt["steps"][1]["stdout"]
        .as_str()
        .unwrap()
        .contains("mock native server"));
    assert!(!receipt.to_string().contains("MUST_NOT_LEAK"));
    eprintln!(
        "R3D_RUST_MODEL_FREE_FAKE_BUNDLE_ELAPSED_MS={}",
        started.elapsed().as_millis()
    );
}
#[test]
fn first_run_cli_times_out_and_cleans_owned_process() {
    let slow = r#"
fn main(){
    if std::env::args().nth(1).as_deref()!=Some("--version") { std::process::exit(2); }
    std::thread::sleep(std::time::Duration::from_secs(4));
    println!("too late");
}
"#;
    let (_root, archive) = fixture(slow);
    let started = Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("release-first-run")
        .arg(&archive)
        .args(["--timeout-seconds", "1"])
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "hung fake server must be rejected"
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["verdict"], "FAIL");
    assert_eq!(receipt["steps"][0]["status"], "PASS");
    assert_eq!(receipt["steps"][1]["status"], "FAIL");
    assert!(receipt["error"].as_str().unwrap().contains("timeout"));
    assert!(
        started.elapsed().as_secs() < 4,
        "timeout must kill child promptly"
    );
}
#[test]
fn first_run_cleans_inherited_grandchild_pipes() {
    // The fake engine returns from --version but leaves a descendant with its
    // inherited stdout/stderr handles open. A single-PID kill cannot end the
    // reader threads; whole-tree containment must make this finish promptly.
    let grandchild = r#"
use std::{process::{Command,Stdio},time::Duration};
fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("--hold") => std::thread::sleep(Duration::from_secs(10)),
        Some("--version") => {
            let _child = Command::new(std::env::current_exe().unwrap())
                .arg("--hold")
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .spawn().unwrap();
            println!("mock server spawned an owned descendant");
        }
        _ => std::process::exit(2),
    }
}
"#;
    let (_root, archive) = fixture(grandchild);
    let start = Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("release-first-run")
        .arg(&archive)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "contained bootstrap failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["verdict"], "PASS");
    assert_eq!(receipt["steps"][1]["status"], "PASS");
    assert!(
        start.elapsed().as_secs() < 7,
        "grandchild held bootstrap pipes open after parent exited"
    );
}

#[test]
fn first_run_timeout_terminates_parent_and_descendant() {
    // Both generations inherit stdout/stderr. Timeout must kill the whole Job
    // or process group *before* the capture readers join.
    let spawning_timeout = r#"
use std::{process::{Command,Stdio},time::Duration};
fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("--hold") => std::thread::sleep(Duration::from_secs(12)),
        Some("--version") => {
            let _child=Command::new(std::env::current_exe().unwrap())
                .arg("--hold")
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .spawn().unwrap();
            println!("spawned owned descendant");
            std::thread::sleep(Duration::from_secs(12));
        }
        _ => std::process::exit(2),
    }
}
"#;
    let (_root, archive) = fixture(spawning_timeout);
    let started = Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("release-first-run")
        .arg(&archive)
        .args(["--timeout-seconds", "1"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["verdict"], "FAIL");
    assert_eq!(receipt["steps"][1]["step"], "engine_version");
    assert_eq!(receipt["steps"][1]["status"], "FAIL");
    assert!(receipt["error"].as_str().unwrap().contains("timeout"));
    assert!(
        started.elapsed().as_secs() < 7,
        "timed-out process descendants kept output pipes open"
    );
}

#[test]
fn first_run_cli_rejects_tampering_before_running_a_binary() {
    let (_root, archive) = fixture(GOOD_SERVER);
    fs::write(&archive, b"not a valid ZIP").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("release-first-run")
        .arg(&archive)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["verdict"], "FAIL");
    assert_eq!(receipt["steps"].as_array().unwrap().len(), 0);
}
