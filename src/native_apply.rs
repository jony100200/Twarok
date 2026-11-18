//! Explicit Rust import of an independently pinned native-source transfer bundle.
//!
//! Never modifies a live inference process. Applying is a separate opt-in CLI
//! operation, requires a clean Git checkout and stages on the destination volume.
//! Each rename is atomic on supported filesystems; the *multi-path transaction*
//! is not crash-atomic, so an interrupted journal is intentionally left for
//! manual recovery rather than deleting original source.
use crate::{native_bundle, native_integrity};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
};

pub(crate) const JOURNAL_PREFIX: &str = ".native-apply-";
pub(crate) const APPLY_LOCK: &str = ".native-apply.lock";
const LOCK_MAGIC: &[u8] = b"TwarokSourceApplyLockV1\n";

pub(crate) fn git_output(root: &Path, arguments: &[&str]) -> Result<Vec<u8>> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(arguments)
        .output()
        .context("git executable not available")?;
    ensure!(out.status.success(), "git checkout acceptance failed");
    Ok(out.stdout)
}

pub(crate) fn ensure_regular_dir(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path).context("expected existing native directory")?;
    ensure!(
        metadata.file_type().is_dir(),
        "native directory must not be a link"
    );
    Ok(())
}

pub(crate) fn ensure_regular_file(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path).context("expected existing source manifest")?;
    ensure!(
        metadata.file_type().is_file(),
        "source file must not be a link"
    );
    Ok(())
}

/// Fail closed if this is not the clean root of an ordinary Git checkout.
pub fn clean_checkout(root: &Path) -> Result<()> {
    let canonical = root.canonicalize().context("repository root unavailable")?;
    let top = git_output(root, &["rev-parse", "--show-toplevel"])?;
    let top = std::str::from_utf8(&top)?.trim();
    ensure!(
        Path::new(top)
            .canonicalize()
            .context("Git checkout root unavailable")?
            == canonical,
        "native import requires repository root, not a subdirectory"
    );
    ensure!(
        git_output(
            root,
            &["status", "--porcelain", "-z", "--untracked-files=all"]
        )?
        .is_empty(),
        "native apply refused: Git checkout is dirty"
    );
    let engine = root.join("engine");
    ensure_regular_dir(&engine)?;
    ensure_regular_dir(&engine.join("native"))?;
    ensure_regular_file(&engine.join("source-manifest.json"))?;
    ensure_regular_file(&engine.join("source-lock.json"))?;
    for entry in fs::read_dir(engine)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        ensure!(
            !name.starts_with(JOURNAL_PREFIX),
            "previous native apply staging exists; inspect/recover before retrying"
        );
    }
    Ok(())
}

/// Stage files use namespaced, new-only paths under engine/ to keep every
/// individual rename on the same filesystem as the existing native source.
fn new_stage(engine: &Path) -> Result<PathBuf> {
    for attempt in 0..64 {
        let name = format!("{JOURNAL_PREFIX}{}-{attempt:02}", std::process::id());
        let path = engine.join(name);
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).context("cannot create same-volume native staging directory"),
        }
    }
    bail!("native import staging name exhausted")
}

/// The marker persists, but the OS-owned exclusive lock does not survive
/// process termination. This avoids treating a crashed process as active.
/// Unrecognised legacy markers fail closed rather than stealing old locks.
pub(crate) struct Lock {
    _file: File,
}
impl Lock {
    pub(crate) fn acquire(engine: &Path) -> Result<Self> {
        let path = engine.join(APPLY_LOCK);
        let (mut file, created) = match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => (file, true),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let metadata = fs::symlink_metadata(&path)?;
                ensure!(
                    metadata.file_type().is_file(),
                    "native import lock must be regular"
                );
                (
                    OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(&path)
                        .context("cannot open persistent native import lock")?,
                    false,
                )
            }
            Err(e) => return Err(e).context("cannot create native import lock"),
        };
        file.try_lock()
            .context("another native import/recovery owns the OS lock")?;
        if created {
            file.write_all(LOCK_MAGIC)?;
            file.sync_all()
                .context("cannot sync native import lock marker")?;
        } else {
            let mut marker = Vec::new();
            file.read_to_end(&mut marker)?;
            ensure!(
                marker == LOCK_MAGIC,
                "unrecognised legacy native lock marker: inspect it before manual removal"
            );
        }
        Ok(Self { _file: file })
    }

    /// True for a held kernel lock or an invalid legacy marker; false for an
    /// unlocked valid marker left by a crashed or completed Rust importer.
    pub(crate) fn active_or_unrecognised(engine: &Path) -> Result<bool> {
        let path = engine.join(APPLY_LOCK);
        let metadata = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e).context("native import lock inaccessible"),
        };
        ensure!(
            metadata.file_type().is_file(),
            "native import lock is not regular"
        );
        let mut file = OpenOptions::new().read(true).write(true).open(&path)?;
        if file.try_lock().is_err() {
            return Ok(true);
        }
        let mut marker = Vec::new();
        file.read_to_end(&mut marker)?;
        Ok(marker != LOCK_MAGIC)
    }
}

fn clean_except_stage(root: &Path, stage: &Path) -> Result<()> {
    let relative = stage
        .strip_prefix(root)
        .context("native staging lies outside the checkout")?
        .to_str()
        .context("staging path not UTF8")?
        .replace('\\', "/");
    let expected_prefix = format!("{relative}/");
    let output = git_output(
        root,
        &["status", "--porcelain", "-z", "--untracked-files=all"],
    )?;
    for line in output.split(|b| *b == 0).filter(|s| !s.is_empty()) {
        ensure!(
            line.len() >= 4 && &line[..3] == b"?? ",
            "tracked checkout changed during staging"
        );
        let path = std::str::from_utf8(&line[3..]).context("Git status path is not UTF8")?;
        ensure!(
            path == format!("engine/{APPLY_LOCK}") || path.starts_with(&expected_prefix),
            "unrelated untracked file appeared during staging"
        );
    }
    Ok(())
}

#[derive(Default)]
struct Progress {
    old_native: bool,
    new_native: bool,
    old_manifest: bool,
    new_manifest: bool,
}

fn transaction<F: FnOnce() -> Result<()>>(
    engine: &Path,
    stage: &Path,
    validate_installed: F,
    fail_after_native: bool,
) -> Result<()> {
    let live_native = engine.join("native");
    let live_manifest = engine.join("source-manifest.json");
    let new_native = stage.join("new-native");
    let new_manifest = stage.join("new-manifest.json");
    let old_native = stage.join("previous-native");
    let old_manifest = stage.join("previous-manifest.json");
    ensure_regular_dir(&live_native)?;
    ensure_regular_file(&live_manifest)?;
    ensure_regular_dir(&new_native)?;
    ensure_regular_file(&new_manifest)?;
    ensure!(
        !old_native.exists() && !old_manifest.exists(),
        "existing apply backup must not be overwritten"
    );

    let mut progress = Progress::default();
    let change = (|| -> Result<()> {
        fs::rename(&live_native, &old_native).context("cannot back up previous native source")?;
        progress.old_native = true;
        fs::rename(&new_native, &live_native).context("cannot install new native source")?;
        progress.new_native = true;
        if fail_after_native {
            bail!("injected failure after native staging");
        }
        fs::rename(&live_manifest, &old_manifest).context("cannot back up previous manifest")?;
        progress.old_manifest = true;
        fs::rename(&new_manifest, &live_manifest).context("cannot install new manifest")?;
        progress.new_manifest = true;
        validate_installed().context("installed source did not pass pinned verification")?;
        Ok(())
    })();

    if let Err(error) = change {
        // Reverse order of operations. Never overwrite a backup; on failure
        // retain everything in stage so manual recovery remains possible.
        let mut restore_errors = Vec::new();
        if progress.new_manifest {
            if let Err(e) = fs::rename(&live_manifest, stage.join("rejected-manifest.json")) {
                restore_errors.push(format!("quarantine new manifest: {e}"));
            }
        }
        if progress.old_manifest {
            if let Err(e) = fs::rename(&old_manifest, &live_manifest) {
                restore_errors.push(format!("restore previous manifest: {e}"));
            }
        }
        if progress.new_native {
            if let Err(e) = fs::rename(&live_native, stage.join("rejected-native")) {
                restore_errors.push(format!("quarantine new source: {e}"));
            }
        }
        if progress.old_native {
            if let Err(e) = fs::rename(&old_native, &live_native) {
                restore_errors.push(format!("restore previous source: {e}"));
            }
        }
        if restore_errors.is_empty() {
            fs::remove_dir_all(stage).context("rollback succeeded but staging cleanup failed")?;
            return Err(error.context("source apply failed; rollback restored previous files"));
        }
        bail!(
            "source apply failed: {error:#}; rollback incomplete, preserve {}: {}",
            stage.display(),
            restore_errors.join("; ")
        );
    }
    // New source verified and both metadata/source files installed. If cleanup
    // fails, leave original backup intact and describe the post-commit issue.
    fs::remove_dir_all(stage).context("new source installed; old backup cleanup failed")?;
    Ok(())
}

/// Opt-in apply. Never call this on the real repository merely to test the
/// migration; use an isolated disposable Git fixture with fault injection.
pub fn apply(root: &Path, folder: &Path) -> Result<Value> {
    clean_checkout(root)?;
    let report = native_bundle::verify(root, folder)?;
    let engine = root.join("engine");
    let _lock = Lock::acquire(&engine)?;
    let stage = new_stage(&engine)?;
    let stage_result = (|| -> Result<Value> {
        let new_native = stage.join("new-native");
        fs::create_dir(&new_native)?;
        let fresh_report = native_bundle::stage_verified(root, folder, &new_native)?;
        ensure!(
            fresh_report == report,
            "incoming bundle changed between passes"
        );
        let mut manifest = fresh_report.clone();
        manifest["status"] = Value::String("native_source_imported_build_unverified".to_owned());
        let manifest_path = stage.join("new-manifest.json");
        let mut new_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&manifest_path)?;
        serde_json::to_writer_pretty(&mut new_file, &manifest)?;
        new_file.write_all(b"\n")?;
        new_file.sync_all()?;
        clean_except_stage(root, &stage)?;
        transaction(
            &engine,
            &stage,
            || {
                let verified = native_integrity::snapshot_report(root)?;
                ensure!(
                    verified["source_complete"] == true
                        && verified["source_digest_verified"] == true
                        && verified["imported_file_count"] == manifest["imported_file_count"],
                    "installed source did not verify as a full pinned source tree"
                );
                Ok(())
            },
            false,
        )?;
        Ok(manifest)
    })();
    if stage_result.is_err() && stage.is_dir() {
        // Do not erase previous-native or previous-manifest on incomplete
        // transaction recovery. These are the user's only recoverable copy.
        if !stage.join("previous-native").exists() && !stage.join("previous-manifest.json").exists()
        {
            let _ = fs::remove_dir_all(&stage);
        }
    }
    stage_result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(label: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("twarok-apply-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        let engine = path.join("engine");
        let stage = engine.join(".native-apply-test");
        fs::create_dir_all(engine.join("native")).unwrap();
        fs::create_dir_all(stage.join("new-native")).unwrap();
        fs::write(engine.join("native/original.cpp"), b"ORIGINAL").unwrap();
        fs::write(engine.join("source-manifest.json"), b"old-manifest").unwrap();
        fs::write(stage.join("new-native/replacement.cpp"), b"REPLACEMENT").unwrap();
        fs::write(stage.join("new-manifest.json"), b"new-manifest").unwrap();
        path
    }

    #[test]
    fn persistent_os_lock_blocks_active_importer_and_reopens_after_exit() {
        let root = std::env::temp_dir().join(format!("twarok-apply-lock-{}", std::process::id()));
        assert!(
            !root.exists(),
            "refusing to replace an existing lock test root"
        );
        fs::create_dir(&root).unwrap();
        let first = Lock::acquire(&root).unwrap();
        assert!(Lock::active_or_unrecognised(&root).unwrap());
        assert!(Lock::acquire(&root).is_err());
        drop(first);
        assert!(root.join(APPLY_LOCK).is_file());
        assert!(!Lock::active_or_unrecognised(&root).unwrap());
        let second = Lock::acquire(&root).unwrap();
        drop(second);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn successful_transaction_replaces_both_files_and_cleans_backup() {
        let path = fixture("success");
        let stage = path.join("engine/.native-apply-test");
        transaction(&path.join("engine"), &stage, || Ok(()), false).unwrap();
        assert!(path.join("engine/native/replacement.cpp").is_file());
        assert_eq!(
            fs::read(path.join("engine/source-manifest.json")).unwrap(),
            b"new-manifest"
        );
        assert!(!stage.exists());
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn failure_between_source_and_manifest_restores_original() {
        let path = fixture("early");
        let stage = path.join("engine/.native-apply-test");
        assert!(transaction(&path.join("engine"), &stage, || Ok(()), true).is_err());
        assert_eq!(
            fs::read(path.join("engine/native/original.cpp")).unwrap(),
            b"ORIGINAL"
        );
        assert_eq!(
            fs::read(path.join("engine/source-manifest.json")).unwrap(),
            b"old-manifest"
        );
        assert!(!stage.exists());
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn failed_installed_verification_restores_original() {
        let path = fixture("verify");
        let stage = path.join("engine/.native-apply-test");
        assert!(transaction(
            &path.join("engine"),
            &stage,
            || bail!("forced post-install mismatch"),
            false
        )
        .is_err());
        assert_eq!(
            fs::read(path.join("engine/native/original.cpp")).unwrap(),
            b"ORIGINAL"
        );
        assert_eq!(
            fs::read(path.join("engine/source-manifest.json")).unwrap(),
            b"old-manifest"
        );
        assert!(!stage.exists());
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    #[ignore = "full 3,517-file read/write Git fixture; execute only with explicit opt-in"]
    fn full_bundle_apply_to_disposable_git_checkout() {
        let source_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let parent = std::env::temp_dir().join(format!("twarok-apply-e2e-{}", std::process::id()));
        assert!(!parent.exists(), "refusing to overwrite a previous fixture");
        let bundle = parent.join("bundle");
        let repo = parent.join("checkout");
        fs::create_dir_all(&parent).unwrap();
        let baseline = crate::native_bundle::tests::generate_full_fixture(&bundle);
        fs::create_dir_all(repo.join("engine/native")).unwrap();
        fs::copy(
            source_root.join("engine/source-lock.json"),
            repo.join("engine/source-lock.json"),
        )
        .unwrap();
        fs::write(
            repo.join("engine/source-manifest.json"),
            b"{\"status\":\"placeholder\"}\n",
        )
        .unwrap();
        fs::write(repo.join("engine/native/old.cpp"), b"old version\n").unwrap();
        assert!(Command::new("git")
            .args(["init", "-q"])
            .arg(&repo)
            .status()
            .unwrap()
            .success());
        assert!(Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["add", "--all"])
            .status()
            .unwrap()
            .success());
        assert!(Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                "baseline"
            ])
            .status()
            .unwrap()
            .success());
        clean_checkout(&repo).unwrap();
        let outcome = apply(&repo, &bundle).unwrap();
        assert_eq!(
            outcome["imported_file_count"],
            baseline["imported_file_count"]
        );
        assert_eq!(outcome["status"], "native_source_imported_build_unverified");
        assert!(!repo.join("engine/native/old.cpp").exists());
        let verified = native_integrity::snapshot_report(&repo).unwrap();
        assert_eq!(verified["source_complete"], true);
        assert_eq!(verified["imported_file_count"], 3744);
        assert_eq!(verified["source_digest_verified"], true);
        assert!(!Lock::active_or_unrecognised(&repo.join("engine")).unwrap());
        assert!(!fs::read_dir(repo.join("engine")).unwrap().any(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(JOURNAL_PREFIX)
        }));
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn clean_checkout_rejects_dirty_root_and_stale_transaction() {
        let path = std::env::temp_dir().join(format!("twarok-apply-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(path.join("engine/native")).unwrap();
        fs::write(path.join("engine/native/foo"), b"ok").unwrap();
        fs::write(path.join("engine/source-manifest.json"), b"{}").unwrap();
        fs::write(path.join("engine/source-lock.json"), b"{}").unwrap();
        assert!(Command::new("git")
            .arg("init")
            .arg("-q")
            .arg(&path)
            .status()
            .unwrap()
            .success());
        assert!(Command::new("git")
            .arg("-C")
            .arg(&path)
            .args(["add", "--all"])
            .status()
            .unwrap()
            .success());
        assert!(Command::new("git")
            .arg("-C")
            .arg(&path)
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
        clean_checkout(&path).unwrap();
        fs::write(path.join("new-untracked"), b"x").unwrap();
        assert!(clean_checkout(&path).is_err());
        fs::remove_file(path.join("new-untracked")).unwrap();
        fs::create_dir(path.join("engine/.native-apply-stale")).unwrap();
        assert!(clean_checkout(&path).is_err());
        fs::remove_dir_all(path).unwrap();
    }
}
