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
    fixture_with_host(server_code, None)
}
fn fixture_with_host(server_code: &str, host_code: Option<&str>) -> (Root, PathBuf) {
    fixture_with_variant(server_code, host_code, "cpu")
}
fn fixture_with_variant(
    server_code: &str,
    host_code: Option<&str>,
    variant: &str,
) -> (Root, PathBuf) {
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
    if let Some(source_code) = host_code {
        let source = root.join("fixture_host.rs");
        fs::write(&source, source_code).unwrap();
        let result = Command::new("rustc")
            .args(["-C", "opt-level=0", "--edition=2021"])
            .arg(&source)
            .arg("-o")
            .arg(&host)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "Rust mock host compile failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    } else {
        fs::copy(env!("CARGO_BIN_EXE_twarok"), &host).unwrap();
    }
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
        variant: variant.into(),
        runtime_dirs: vec![],
        runtime_libs: vec![],
    };
    let result = release_bundle::build(&request).unwrap();
    let archive = PathBuf::from(result["archive"].as_str().unwrap());
    (Root(root), archive)
}

fn gguf_text(buffer: &mut Vec<u8>, text: &str) {
    buffer.extend_from_slice(&(text.len() as u64).to_le_bytes());
    buffer.extend_from_slice(text.as_bytes());
}

// Minimal header-valid GGUF used only with the Rust fake smoke executable.
// It cannot run inference: the model gate is testing header rejection here.
fn mock_gguf(path: &Path, has_tensors: bool, has_architecture: bool) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&(has_tensors as u64).to_le_bytes());
    bytes.extend_from_slice(&(has_architecture as u64).to_le_bytes());
    if has_architecture {
        gguf_text(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        gguf_text(&mut bytes, "llama");
    }
    if has_tensors {
        gguf_text(&mut bytes, "token.weight");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&4_i64.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
    }
    bytes.resize(8192, 0);
    fs::write(path, bytes).unwrap();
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

// Synthetic receipt: tests release transport/validation, never real inference.
const MOCK_SMOKE_HOST: &str = r###"
use std::env;
fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--help") => println!("mock host help (not inference)"),
        Some("smoke") => {
            let model_at = args.iter().position(|s| s == "--model").unwrap();
            let bytes = std::fs::metadata(&args[model_at + 1]).unwrap().len();
            if !args.iter().any(|s| s == "--execute")
                || !args.iter().any(|s| s == "--server")
                || !args.windows(2).any(|p| p == ["--runs", "1"])
                || !args.windows(2).any(|p| p == ["--backend", "cpu"]) {
                std::process::exit(55);
            }
            println!(r#"{{"schema":"twarok.managed_smoke.v1","workload":"arithmetic","backend_kind":"cpu","model_bytes":{},"startup_ms":5.0,"all_output_pairs_match":true,"arithmetic_fixture":{{"all_correct":true}},"native_process_stopped":true,"native_gpu_offload":{{"positive_gpu_offload_reported":false}},"gpu_process_memory":{{"positive_gpu_allocation_measured":false}},"model_path":"SECRET_MUST_NOT_LEAK","padding":"{}"}}"#, bytes, "Q".repeat(1500));
        }
        _ => std::process::exit(9),
    }
}
"###;

// The mock claims success at the process level but sends untrustworthy smoke
// output. Every case must fail closed without publishing the child output.
const ADVERSARIAL_SMOKE_HOST: &str = r###"
use std::{env, path::Path};
fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--help") => println!("mock host help"),
        Some("smoke") => {
            if !args.iter().any(|s| s == "--execute") {
                std::process::exit(5);
            }
            let i = args.iter().position(|s| s == "--model").unwrap();
            let model = Path::new(&args[i + 1]);
            let bytes = std::fs::metadata(model).unwrap().len();
            match model.file_name().unwrap().to_str().unwrap() {
                "wrong-answer.gguf" => println!(r#"{{"schema":"twarok.managed_smoke.v1","workload":"arithmetic","backend_kind":"cpu","model_bytes":{},"startup_ms":5.0,"all_output_pairs_match":true,"arithmetic_fixture":{{"all_correct":false}},"native_process_stopped":true,"secret":"PRIVATE_MODEL_OUTPUT"}}"#, bytes),
                "invalid-json.gguf" => println!("{{ PRIVATE_MODEL_OUTPUT not JSON"),
                "oversized.gguf" => println!("{}PRIVATE_MODEL_OUTPUT", "X".repeat(1024 * 1024)),
                _ => std::process::exit(8),
            }
        }
        _ => std::process::exit(9),
    }
}
"###;

#[test]
fn first_token_cli_rejects_deceptive_smoke_output_without_leaking_it() {
    let (root, archive) = fixture_with_host(GOOD_SERVER, Some(ADVERSARIAL_SMOKE_HOST));
    for (name, expected_error) in [
        ("wrong-answer.gguf", "correct"),
        ("invalid-json.gguf", "valid bounded JSON"),
        ("oversized.gguf", "output too large"),
    ] {
        let model = root.0.join(name);
        mock_gguf(&model, true, true);
        let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
            .arg("release-first-run")
            .arg(&archive)
            .arg("--model")
            .arg(&model)
            .arg("--execute-model")
            .output()
            .unwrap();
        assert!(!output.status.success(), "{name} must fail closed");
        let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(receipt["verdict"], "FAIL", "{name}");
        assert_eq!(receipt["first_token_verified"], false, "{name}");
        assert_eq!(receipt["steps"][2]["step"], "first_token", "{name}");
        assert_eq!(receipt["steps"][2]["status"], "FAIL", "{name}");
        assert!(
            receipt["error"].as_str().unwrap().contains(expected_error),
            "unexpected {name} error: {receipt}"
        );
        assert!(!receipt.to_string().contains("PRIVATE_MODEL_OUTPUT"));
        assert!(!receipt.to_string().contains(name));
    }
}

#[test]
fn explicit_first_token_cli_accepts_only_strict_redacted_owned_smoke() {
    let (root, archive) = fixture_with_host(GOOD_SERVER, Some(MOCK_SMOKE_HOST));
    let model = root.0.join("secret-model.gguf");
    mock_gguf(&model, true, true);
    let missing_opt_in = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .args(["release-first-run"])
        .arg(&archive)
        .arg("--model")
        .arg(&model)
        .output()
        .unwrap();
    assert!(
        !missing_opt_in.status.success(),
        "model flag must require explicit opt-in"
    );

    let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("release-first-run")
        .arg(&archive)
        .arg("--model")
        .arg("secret-model.gguf")
        .arg("--execute-model")
        .current_dir(&root.0)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["verdict"], "PASS", "{receipt}");
    assert_eq!(receipt["model_free"], false);
    assert_eq!(receipt["first_token_verified"], true);
    assert_eq!(receipt["steps"].as_array().unwrap().len(), 3);
    assert_eq!(receipt["steps"][2]["step"], "first_token");
    assert_eq!(receipt["steps"][2]["status"], "PASS");
    assert_eq!(receipt["steps"][2]["smoke"]["model_bytes"], 8192);
    assert!(!receipt.to_string().contains("SECRET_MUST_NOT_LEAK"));
    assert!(!receipt.to_string().contains("secret-model.gguf"));
    assert!(!receipt.to_string().contains(&"Q".repeat(500)));
}

#[test]
fn first_token_cli_refuses_gpu_variant_mismatch_before_launch() {
    let (root, archive) = fixture_with_host(GOOD_SERVER, Some(MOCK_SMOKE_HOST));
    let model = root.0.join("mock.gguf");
    mock_gguf(&model, true, true);
    let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("release-first-run")
        .arg(&archive)
        .arg("--model")
        .arg(&model)
        .args(["--execute-model", "--backend", "sycl"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["verdict"], "FAIL");
    assert!(!receipt["first_token_verified"].as_bool().unwrap());
    assert!(receipt["steps"].as_array().unwrap().is_empty());
}

#[test]
fn first_token_cli_refuses_cpu_on_gpu_archive_before_launch() {
    let (root, archive) = fixture_with_variant(GOOD_SERVER, Some(MOCK_SMOKE_HOST), "vulkan");
    let model = root.0.join("private-mismatch.gguf");
    mock_gguf(&model, true, true);
    let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("release-first-run")
        .arg(&archive)
        .arg("--model")
        .arg(&model)
        .args(["--execute-model", "--backend", "cpu"])
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "CPU acceptance must use a CPU ZIP"
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["verdict"], "FAIL");
    assert_eq!(receipt["first_token_verified"], false);
    assert!(receipt["steps"].as_array().unwrap().is_empty());
    assert!(receipt["error"]
        .as_str()
        .unwrap()
        .contains("does not match"));
    assert!(!receipt.to_string().contains("private-mismatch.gguf"));
}

#[test]
fn first_token_cli_rejects_invalid_gguf_before_any_bundle_executable_starts() {
    let (root, archive) = fixture_with_host(GOOD_SERVER, Some(MOCK_SMOKE_HOST));
    for (name, mode, expected_error) in [
        ("bad-magic.gguf", 0, "invalid GGUF magic"),
        ("no-tensors.gguf", 1, "GGUF has no tensors"),
        ("no-architecture.gguf", 2, "GGUF has no architecture"),
    ] {
        let model = root.0.join(name);
        match mode {
            0 => fs::write(&model, vec![17_u8; 8192]).unwrap(),
            1 => mock_gguf(&model, false, true),
            _ => mock_gguf(&model, true, false),
        }
        let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
            .arg("release-first-run")
            .arg(&archive)
            .arg("--model")
            .arg(&model)
            .arg("--execute-model")
            .output()
            .unwrap();
        assert!(!output.status.success(), "{name} must be rejected");
        let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(receipt["verdict"], "FAIL", "{name}");
        assert_eq!(receipt["first_token_verified"], false, "{name}");
        assert!(receipt["steps"].as_array().unwrap().is_empty(), "{name}");
        assert!(
            receipt["error"].as_str().unwrap().contains(expected_error),
            "unexpected {name} error: {receipt}"
        );
        assert!(!receipt.to_string().contains(name));
    }
}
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
