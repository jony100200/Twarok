//! Black-box, model-free Rust CLI acceptance for release-build/release-verify.
//! Catches Windows main-thread stack issues that library-only tests miss.
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn git(root: &Path, args: &[&str]) {
    let result = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .expect("git fixture must run");
    assert!(result.status.success(), "git fixture failed");
}
fn temp_fixture(label: &str) -> PathBuf {
    let root =
        std::env::temp_dir().join(format!("twarok-release-cli-{label}-{}", std::process::id()));
    assert!(!root.exists(), "fixture already exists; refusing overwrite");
    fs::create_dir_all(root.join("native")).unwrap();
    fs::write(root.join("twarok.exe"), b"\0MZ-host").unwrap();
    fs::write(root.join("native/llama-server.exe"), b"\0MZ-server").unwrap();
    fs::write(root.join("native/ggml.dll"), b"\0MZ-ggml").unwrap();
    fs::write(root.join("native/private.gguf"), b"\0NOT_PUBLISHED").unwrap();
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
            "fixture",
        ],
    );
    root
}
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_twarok"))
        .args(args)
        .output()
        .unwrap()
}
#[test]
fn release_help_and_reproducible_real_cli_builds() {
    let help = run(&["--help"]);
    assert!(
        help.status.success(),
        "CLI main thread must not overflow on --help"
    );
    assert!(String::from_utf8_lossy(&help.stdout).contains("release-build"));
    let root = temp_fixture("repro");
    let native = root.join("native");
    let host = root.join("twarok.exe");
    let a = root.join("build-one");
    let b = root.join("build-two");
    let build = |dir: &Path| {
        let output = run(&[
            "release-build",
            "--root",
            root.to_str().unwrap(),
            "--host",
            host.to_str().unwrap(),
            "--native-dir",
            native.to_str().unwrap(),
            "--output-dir",
            dir.to_str().unwrap(),
            "--platform",
            "windows-x86_64",
        ]);
        assert!(
            output.status.success(),
            "release-build failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let first = build(&a);
    let second = build(&b);
    assert_eq!(first["status"], "PASS");
    assert_eq!(first["files"], 4);
    assert_eq!(first["sha256"], second["sha256"]);
    let name = "twarok-0.1.0-windows-x86_64.zip";
    assert_eq!(
        fs::read(a.join(name)).unwrap(),
        fs::read(b.join(name)).unwrap()
    );
    let zip = a.join(name);
    let verify = run(&["release-verify", zip.to_str().unwrap()]);
    assert!(
        verify.status.success(),
        "release-verify failed: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let receipt: Value = serde_json::from_slice(&verify.stdout).unwrap();
    assert_eq!(receipt["files"], 4);
    let duplicate = run(&[
        "release-build",
        "--root",
        root.to_str().unwrap(),
        "--host",
        host.to_str().unwrap(),
        "--native-dir",
        native.to_str().unwrap(),
        "--output-dir",
        a.to_str().unwrap(),
        "--platform",
        "windows-x86_64",
    ]);
    assert!(
        !duplicate.status.success(),
        "release must not overwrite a published ZIP"
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn release_build_refuses_dirty_checkout_without_creating_zip() {
    let root = temp_fixture("dirty");
    fs::write(root.join("native/llama-server.exe"), b"CHANGED").unwrap();
    let native = root.join("native");
    let host = root.join("twarok.exe");
    let out = root.join("out");
    let result = run(&[
        "release-build",
        "--root",
        root.to_str().unwrap(),
        "--host",
        host.to_str().unwrap(),
        "--native-dir",
        native.to_str().unwrap(),
        "--output-dir",
        out.to_str().unwrap(),
        "--platform",
        "windows-x86_64",
    ]);
    assert!(
        !result.status.success(),
        "dirty tracked source must be refused"
    );
    assert!(!out.join("twarok-0.1.0-windows-x86_64.zip").exists());
    fs::remove_dir_all(root).unwrap();
}
