//! Explicit recovery of an interrupted native import, without trusting staged data.
//!
//! Never guesses which staged source to install. Before restoring old files it
//! verifies every candidate against the repository's Git index (Git blob SHA-1).
//! Quarantined new files remain in the transaction directory for inspection;
//! recovery never silently discards or merges either source tree.
use crate::{
    native_apply::{
        ensure_regular_dir, ensure_regular_file, git_output, Lock, APPLY_LOCK, JOURNAL_PREFIX,
    },
    native_integrity::{pinned_bytes, MAX_FILES, MAX_FILE_BYTES},
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

#[derive(Debug)]
struct Saved {
    sha: String,
    #[cfg(unix)]
    mode: String,
}

fn existing_kind(path: &Path, directory: bool) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(m) => {
            ensure!(
                if directory {
                    m.file_type().is_dir()
                } else {
                    m.file_type().is_file()
                },
                "recovery path has unexpected type or is a symlink: {}",
                path.display()
            );
            Ok(true)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("recovery path unreadable: {}", path.display())),
    }
}

fn check_root(root: &Path) -> Result<PathBuf> {
    let canonical = root
        .canonicalize()
        .context("recovery repository root unavailable")?;
    let git_top = git_output(root, &["rev-parse", "--show-toplevel"])?;
    ensure!(
        Path::new(std::str::from_utf8(&git_top)?.trim())
            .canonicalize()
            .context("Git root unavailable")?
            == canonical,
        "recovery requires the top-level Git checkout"
    );
    let engine = root.join("engine");
    ensure_regular_dir(&engine)?;
    ensure_regular_file(&engine.join("source-lock.json"))?;
    Ok(engine)
}

fn checked_journal(engine: &Path, name: &str) -> Result<PathBuf> {
    ensure!(
        name.starts_with(JOURNAL_PREFIX)
            && name.len() > JOURNAL_PREFIX.len()
            && name[JOURNAL_PREFIX.len()..]
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-'),
        "journal must be a simple .native-apply-* directory name, not a path"
    );
    let journal = engine.join(name);
    ensure_regular_dir(&journal)?;
    Ok(journal)
}

fn git_index(root: &Path) -> Result<(BTreeMap<String, Saved>, Saved)> {
    let output = git_output(
        root,
        &[
            "ls-files",
            "--stage",
            "-z",
            "--",
            "engine/native",
            "engine/source-manifest.json",
        ],
    )?;
    let mut native = BTreeMap::new();
    let mut manifest = None;
    for row in output.split(|c| *c == 0).filter(|r| !r.is_empty()) {
        let tab = row
            .iter()
            .position(|b| *b == b'\t')
            .context("malformed Git index row")?;
        let meta = std::str::from_utf8(&row[..tab]).context("Git index metadata invalid")?;
        let path = std::str::from_utf8(&row[tab + 1..]).context("Git index path invalid")?;
        let mut fields = meta.split(' ');
        let mode = fields.next().context("Git index mode missing")?;
        let sha = fields.next().context("Git index hash missing")?;
        let stage = fields.next().context("Git index stage missing")?;
        ensure!(
            fields.next().is_none() && stage == "0",
            "unmerged Git index"
        );
        ensure!(
            matches!(mode, "100644" | "100755"),
            "unsafe Git index native source mode"
        );
        ensure!(
            sha.len() == 40
                && sha
                    .bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "only ordinary SHA-1 Git source indexes are supported"
        );
        let value = Saved {
            sha: sha.to_owned(),
            #[cfg(unix)]
            mode: mode.to_owned(),
        };
        if path == "engine/source-manifest.json" {
            ensure!(
                manifest.replace(value).is_none(),
                "duplicate indexed source manifest"
            );
        } else if let Some(relative) = path.strip_prefix("engine/native/") {
            ensure!(
                !relative.is_empty()
                    && !relative
                        .split('/')
                        .any(|p| p.is_empty() || p == "." || p == ".."),
                "unsafe indexed native source path"
            );
            ensure!(
                native.insert(relative.to_owned(), value).is_none(),
                "duplicate indexed native source"
            );
        } else {
            bail!("unexpected indexed recovery path");
        }
    }
    ensure!(
        !native.is_empty() && native.len() <= MAX_FILES,
        "empty or oversized Git index native source"
    );
    Ok((
        native,
        manifest.context("Git index has no source manifest")?,
    ))
}

fn check_file(path: &Path, expected: &Saved) -> Result<()> {
    ensure_regular_file(path)?;
    let meta = fs::symlink_metadata(path)?;
    ensure!(meta.len() <= MAX_FILE_BYTES, "indexed file is oversized");
    let bytes = fs::read(path)?;
    pinned_bytes(&path.to_string_lossy(), &bytes, &expected.sha)
        .context("original source no longer matches Git index")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let executable = meta.permissions().mode() & 0o111 != 0;
        ensure!(
            executable == (expected.mode == "100755"),
            "indexed original executable permission mismatch"
        );
    }
    Ok(())
}

fn check_native_tree(path: &Path, expected: &BTreeMap<String, Saved>) -> Result<()> {
    ensure_regular_dir(path)?;
    let mut discovered = BTreeSet::new();
    let mut dirs = vec![path.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            ensure!(!file_type.is_symlink(), "source backup contains symlink");
            if file_type.is_dir() {
                dirs.push(entry.path());
                continue;
            }
            ensure!(file_type.is_file(), "source backup contains a special file");
            let name = entry
                .path()
                .strip_prefix(path)?
                .to_str()
                .context("source backup filename not UTF8")?
                .replace('\\', "/");
            let indexed = expected
                .get(&name)
                .with_context(|| format!("unindexed file in native backup: {name}"))?;
            check_file(&entry.path(), indexed)?;
            ensure!(discovered.insert(name), "duplicate source backup path");
            ensure!(
                discovered.len() <= MAX_FILES,
                "source backup contains too many files"
            );
        }
    }
    ensure!(
        discovered.len() == expected.len()
            && discovered
                .iter()
                .map(String::as_str)
                .eq(expected.keys().map(String::as_str)),
        "source backup missing indexed original files"
    );
    Ok(())
}

struct State {
    engine: PathBuf,
    journal: PathBuf,
    old_native: bool,
    old_manifest: bool,
    live_native: bool,
    live_manifest: bool,
    lock_present: bool,
}

fn state(root: &Path, name: &str) -> Result<State> {
    let engine = check_root(root)?;
    let journal = checked_journal(&engine, name)?;
    let old_native = existing_kind(&journal.join("previous-native"), true)?;
    let old_manifest = existing_kind(&journal.join("previous-manifest.json"), false)?;
    let live_native = existing_kind(&engine.join("native"), true)?;
    let live_manifest = existing_kind(&engine.join("source-manifest.json"), false)?;
    ensure!(
        old_native || live_native,
        "neither prior native source nor live native source exists"
    );
    ensure!(
        old_manifest || live_manifest,
        "neither prior manifest nor live manifest exists"
    );
    let (indexed, manifest) = git_index(root)?;
    let selected_native = if old_native {
        journal.join("previous-native")
    } else {
        engine.join("native")
    };
    let selected_manifest = if old_manifest {
        journal.join("previous-manifest.json")
    } else {
        engine.join("source-manifest.json")
    };
    check_native_tree(&selected_native, &indexed)?;
    check_file(&selected_manifest, &manifest)?;
    let lock_present = Lock::active_or_unrecognised(&engine)?;
    Ok(State {
        engine,
        journal,
        old_native,
        old_manifest,
        live_native,
        live_manifest,
        lock_present,
    })
}

/// Read-only inspection. Does not assume an old backup directory is trustworthy.
pub fn inspect(root: &Path, name: &str) -> Result<Value> {
    let current = state(root, name)?;
    Ok(json!({
        "schema":"twarok.native_recovery.v1",
        "status": if current.old_native || current.old_manifest {"ORIGINAL_VERIFIED"} else {"ALREADY_ORIGINAL"},
        "journal":name,
        "prior_native_backup":current.old_native,
        "prior_manifest_backup":current.old_manifest,
        "live_native_present":current.live_native,
        "live_manifest_present":current.live_manifest,
        "active_or_stale_lock":current.lock_present,
        "restore_available":!current.lock_present && (current.old_native || current.old_manifest),
        "verification":"all original source and manifest Git blob IDs match index"
    }))
}

fn reject_unrelated_changes(root: &Path, journal: &Path) -> Result<()> {
    let output = git_output(
        root,
        &[
            "status",
            "--porcelain",
            "-z",
            "--no-renames",
            "--untracked-files=all",
        ],
    )?;
    let journal_rel = journal
        .strip_prefix(root)
        .context("journal is outside checkout")?
        .to_str()
        .context("journal path is not UTF8")?
        .replace('\\', "/");
    let prefix = format!("{journal_rel}/");
    for row in output.split(|c| *c == 0).filter(|r| !r.is_empty()) {
        ensure!(
            row.len() >= 4 && row[2] == b' ',
            "invalid Git working-tree status"
        );
        let rel = std::str::from_utf8(&row[3..]).context("Git working-tree path not UTF8")?;
        ensure!(
            rel == "engine/source-manifest.json"
                || rel.starts_with("engine/native/")
                || rel == format!("engine/{APPLY_LOCK}")
                || rel.starts_with(&prefix),
            "recovery refused: unrelated Git changes exist"
        );
    }
    Ok(())
}

/// Explicit opt-in recovery of the PREVIOUS Git-index-verified native tree.
/// Does not delete the journal: transferred/rejected data remain recoverable.
pub fn restore(root: &Path, name: &str) -> Result<Value> {
    let preliminary = state(root, name)?;
    ensure!(
        preliminary.old_native || preliminary.old_manifest,
        "no previous native source or manifest backup to restore"
    );
    // Atomic exclusive creation prevents a second Rust importer from working
    // concurrently. Stale locks must be inspected by the operator, not stolen.
    let _lock = Lock::acquire(&preliminary.engine)?;
    let mut current = state(root, name)?;
    reject_unrelated_changes(root, &current.journal)?;
    if current.old_native {
        if current.live_native {
            let target = current.journal.join("recovery-rejected-native");
            ensure!(
                !existing_kind(&target, true)?,
                "existing rejected native source must be inspected"
            );
            fs::rename(current.engine.join("native"), &target)
                .context("cannot quarantine partially installed native source")?;
        }
        fs::rename(
            current.journal.join("previous-native"),
            current.engine.join("native"),
        )
        .context("cannot restore original native source")?;
    }
    if current.old_manifest {
        if current.live_manifest {
            let target = current.journal.join("recovery-rejected-manifest.json");
            ensure!(
                !existing_kind(&target, false)?,
                "existing rejected manifest must be inspected"
            );
            fs::rename(current.engine.join("source-manifest.json"), &target)
                .context("cannot quarantine partially installed source manifest")?;
        }
        fs::rename(
            current.journal.join("previous-manifest.json"),
            current.engine.join("source-manifest.json"),
        )
        .context("cannot restore original source manifest")?;
    }
    current = state(root, name)?;
    ensure!(
        !current.old_native
            && !current.old_manifest
            && current.live_native
            && current.live_manifest,
        "recovery incomplete, inspect journal and retry"
    );
    Ok(json!({
        "schema":"twarok.native_recovery.v1",
        "status":"ORIGINAL_RESTORED",
        "journal":name,
        "verification":"all restored native files and manifest match Git index",
        "journal_retained":true,
        "next_action":"inspect and explicitly clean retained transaction directory before any new apply"
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn fixture(label: &str) -> (PathBuf, String) {
        let root =
            std::env::temp_dir().join(format!("twarok-recover-{label}-{}", std::process::id()));
        assert!(
            !root.exists(),
            "old test fixture present; refusing overwrite"
        );
        fs::create_dir_all(root.join("engine/native")).unwrap();
        fs::write(root.join("engine/native/old.cpp"), b"old source\n").unwrap();
        fs::write(
            root.join("engine/source-manifest.json"),
            b"{\"old\":true}\n",
        )
        .unwrap();
        fs::write(root.join("engine/source-lock.json"), b"pinned fixture\n").unwrap();
        let status = Command::new("git")
            .args(["init", "-q"])
            .arg(&root)
            .status()
            .unwrap();
        assert!(status.success());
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
                "baseline"
            ])
            .status()
            .unwrap()
            .success());
        let name = ".native-apply-interrupted".to_owned();
        fs::create_dir(root.join("engine").join(&name)).unwrap();
        (root, name)
    }

    #[test]
    fn unlocked_persistent_lock_allows_verified_crash_recovery() {
        let (root, name) = fixture("unlocked-kernel");
        let engine = root.join("engine");
        let journal = engine.join(&name);
        fs::rename(engine.join("native"), journal.join("previous-native")).unwrap();
        let live_owner = Lock::acquire(&engine).unwrap();
        assert!(Lock::active_or_unrecognised(&engine).unwrap());
        assert!(restore(&root, &name).is_err());
        drop(live_owner); // simulates OS releasing a kernel lock on process exit
        assert!(!Lock::active_or_unrecognised(&engine).unwrap());
        assert_eq!(
            restore(&root, &name).unwrap()["status"],
            "ORIGINAL_RESTORED"
        );
        assert!(engine.join("native/old.cpp").is_file());
        assert!(engine.join(APPLY_LOCK).exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn inspect_is_read_only_and_restoration_requires_real_backup() {
        let (root, name) = fixture("clean");
        let report = inspect(&root, &name).unwrap();
        assert_eq!(report["status"], "ALREADY_ORIGINAL");
        assert_eq!(report["restore_available"], false);
        assert!(restore(&root, &name).is_err());
        assert!(root.join("engine/native/old.cpp").is_file());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn restore_after_original_source_rename_without_new_install() {
        let (root, name) = fixture("after-old");
        let engine = root.join("engine");
        let stage = engine.join(&name);
        fs::rename(engine.join("native"), stage.join("previous-native")).unwrap();
        assert_eq!(inspect(&root, &name).unwrap()["prior_native_backup"], true);
        assert_eq!(
            restore(&root, &name).unwrap()["status"],
            "ORIGINAL_RESTORED"
        );
        assert!(engine.join("native/old.cpp").is_file());
        assert!(engine.join("source-manifest.json").is_file());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn restore_after_new_native_and_new_manifest_quarantines_both() {
        let (root, name) = fixture("after-new");
        let engine = root.join("engine");
        let stage = engine.join(&name);
        fs::rename(engine.join("native"), stage.join("previous-native")).unwrap();
        fs::create_dir(engine.join("native")).unwrap();
        fs::write(engine.join("native/new.cpp"), b"new data").unwrap();
        fs::rename(
            engine.join("source-manifest.json"),
            stage.join("previous-manifest.json"),
        )
        .unwrap();
        fs::write(engine.join("source-manifest.json"), b"{\"new\":true}\n").unwrap();
        assert_eq!(
            restore(&root, &name).unwrap()["status"],
            "ORIGINAL_RESTORED"
        );
        assert!(engine.join("native/old.cpp").is_file());
        assert!(!engine.join("native/new.cpp").exists());
        assert!(stage.join("recovery-rejected-native/new.cpp").is_file());
        assert!(stage.join("recovery-rejected-manifest.json").is_file());
        assert_eq!(
            fs::read(engine.join("source-manifest.json")).unwrap(),
            b"{\"old\":true}\n"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn partial_recovery_resumes_without_discarding_quarantined_data() {
        let (root, name) = fixture("resume");
        let engine = root.join("engine");
        let stage = engine.join(&name);
        fs::rename(engine.join("native"), stage.join("previous-native")).unwrap();
        fs::create_dir(engine.join("native")).unwrap();
        fs::write(engine.join("native/new.cpp"), b"new data").unwrap();
        fs::rename(
            engine.join("source-manifest.json"),
            stage.join("previous-manifest.json"),
        )
        .unwrap();
        fs::rename(
            engine.join("native"),
            stage.join("recovery-rejected-native"),
        )
        .unwrap();
        fs::rename(stage.join("previous-native"), engine.join("native")).unwrap();
        assert_eq!(
            restore(&root, &name).unwrap()["status"],
            "ORIGINAL_RESTORED"
        );
        assert!(engine.join("native/old.cpp").exists());
        assert!(stage.join("recovery-rejected-native/new.cpp").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn restore_after_manifest_backed_up_but_not_installed() {
        let (root, name) = fixture("manifest-gap");
        let engine = root.join("engine");
        let journal = engine.join(&name);
        fs::rename(engine.join("native"), journal.join("previous-native")).unwrap();
        fs::create_dir(engine.join("native")).unwrap();
        fs::write(engine.join("native/new.cpp"), b"partially installed\n").unwrap();
        fs::rename(
            engine.join("source-manifest.json"),
            journal.join("previous-manifest.json"),
        )
        .unwrap();
        assert!(!engine.join("source-manifest.json").exists());
        assert_eq!(
            inspect(&root, &name).unwrap()["status"],
            "ORIGINAL_VERIFIED"
        );
        assert_eq!(
            restore(&root, &name).unwrap()["status"],
            "ORIGINAL_RESTORED"
        );
        assert!(engine.join("native/old.cpp").is_file());
        assert_eq!(
            fs::read(engine.join("source-manifest.json")).unwrap(),
            b"{\"old\":true}\n"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn tampered_manifest_backup_and_quarantine_collision_are_rejected() {
        let (root, name) = fixture("manifest-tamper");
        let engine = root.join("engine");
        let journal = engine.join(&name);
        fs::rename(
            engine.join("source-manifest.json"),
            journal.join("previous-manifest.json"),
        )
        .unwrap();
        fs::write(engine.join("source-manifest.json"), b"{\"new\":true}\n").unwrap();
        fs::write(journal.join("previous-manifest.json"), b"unverified").unwrap();
        assert!(inspect(&root, &name).is_err());
        assert!(restore(&root, &name).is_err());
        fs::write(journal.join("previous-manifest.json"), b"{\"old\":true}\n").unwrap();
        fs::write(journal.join("recovery-rejected-manifest.json"), b"reserved").unwrap();
        assert!(restore(&root, &name).is_err());
        assert_eq!(
            fs::read(journal.join("previous-manifest.json")).unwrap(),
            b"{\"old\":true}\n"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn tampered_original_backup_and_stale_lock_fail_closed() {
        let (root, name) = fixture("tamper");
        let engine = root.join("engine");
        let stage = engine.join(&name);
        fs::rename(engine.join("native"), stage.join("previous-native")).unwrap();
        fs::write(stage.join("previous-native/old.cpp"), b"corrupted").unwrap();
        assert!(inspect(&root, &name).is_err());
        assert!(restore(&root, &name).is_err());
        assert!(!engine.join("native").exists());
        fs::write(stage.join("previous-native/old.cpp"), b"old source\n").unwrap();
        fs::write(engine.join(APPLY_LOCK), b"stale").unwrap();
        assert_eq!(inspect(&root, &name).unwrap()["active_or_stale_lock"], true);
        assert!(restore(&root, &name).is_err());
        assert!(!engine.join("native").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn reject_journal_path_traversal_and_unrelated_checkout_changes() {
        let (root, name) = fixture("paths");
        assert!(inspect(&root, "../outside").is_err());
        assert!(inspect(&root, ".native-apply-../").is_err());
        let engine = root.join("engine");
        fs::rename(
            engine.join("native"),
            engine.join(&name).join("previous-native"),
        )
        .unwrap();
        fs::write(root.join("unknown.txt"), b"unrelated work").unwrap();
        assert!(restore(&root, &name).is_err());
        assert!(!engine.join("native").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
