//! Repository privacy acceptance. This replaces the Python privacy gate,
//! preserving its tracked-file checks, pinned native npm configuration and
//! public-guide pattern checks without adding Rust dependencies.
//!
//! The tool prints only rule identifiers, never offending file contents.
use anyhow::{bail, ensure, Context, Result};
use regex::bytes::Regex;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Command, Stdio},
    sync::OnceLock,
    thread,
};

const PRIVATE_NAMES: &[&str] = &[
    ".env",
    "settings.local.json",
    "local_settings.py",
    "credentials.json",
    "secrets.json",
    "id_rsa",
    "id_ed25519",
    "known_hosts",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "cookies.txt",
    "token.json",
    "tokens.json",
];
const PRIVATE_DIRS: &[&str] = &[
    ".ssh",
    ".aws",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".idea",
    ".vscode",
    ".cache",
];
const PRIVATE_SUFFIXES: &[&str] = &[".pem", ".p12", ".pfx", ".jks", ".keystore"];
const PINNED_NATIVE_NPMRC: &str = "engine/native/tools/ui/.npmrc";
const PINNED_NATIVE_NPMRC_SHA: &str = "fd58f2418d44aee6955b58e87ff1fe5aed2082b1";
/// The version before it, reviewed: three npm safety switches, no credentials.
const EARLIER_NATIVE_NPMRC_SHA: &str = "0a690322a452d2da8990615bc9823cda6cd055c9";
const PUBLIC_GUIDES: &[&str] = &["README.md", "engine/README.md"];

/// Match the legacy gate's repository-relative private-file classification.
pub fn private_path(path: &str) -> bool {
    let normalized = path.replace('\\', "/");
    let parts: Vec<&str> = normalized
        .split('/')
        .filter(|piece| !piece.is_empty() && *piece != ".")
        .collect();
    if parts.is_empty() || parts.contains(&"..") {
        return true;
    }
    let lower: Vec<String> = parts.iter().map(|p| p.to_ascii_lowercase()).collect();
    let Some(name) = lower.last() else {
        return true;
    };
    lower[..lower.len() - 1]
        .iter()
        .any(|piece| PRIVATE_DIRS.contains(&piece.as_str()))
        || PRIVATE_NAMES.contains(&name.as_str())
        || PRIVATE_SUFFIXES.iter().any(|suffix| name.ends_with(suffix))
        || (name.starts_with(".env.") && name != ".env.example" && name != ".env.sample")
        || matches!(
            name.as_str(),
            "settings.local.yaml" | "settings.local.yml" | "settings.local.toml"
        )
}

fn ascii_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Python regex compatibility for drive-root syntax: (not word) Letter:/ or Letter:\.
fn windows_absolute(text: &str) -> bool {
    let data = text.as_bytes();
    data.windows(3).enumerate().any(|(i, window)| {
        window[0].is_ascii_alphabetic()
            && window[1] == b':'
            && matches!(window[2], b'/' | b'\\')
            && (i == 0 || !ascii_word(data[i - 1]))
    })
}

/// Python regex compatibility for /home/<user> and /Users/<user>.
fn user_home(text: &str) -> bool {
    let data = text.as_bytes();
    for (i, _) in data.iter().enumerate() {
        for prefix in [b"/home/".as_slice(), b"/Users/".as_slice()] {
            if data[i..].starts_with(prefix)
                && (i == 0 || (!ascii_word(data[i - 1]) && data[i - 1] != b'/'))
            {
                if let Some(&next) = data.get(i + prefix.len()) {
                    if !next.is_ascii_whitespace() && !matches!(next, b'/' | b'<' | b'>') {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn parse_octet(data: &[u8], pos: &mut usize) -> bool {
    let from = *pos;
    while *pos < data.len() && data[*pos].is_ascii_digit() && *pos - from < 3 {
        *pos += 1;
    }
    *pos > from
}
fn consume_dot(data: &[u8], pos: &mut usize) -> bool {
    if data.get(*pos) == Some(&b'.') {
        *pos += 1;
        true
    } else {
        false
    }
}

fn private_lan(text: &str) -> bool {
    let data = text.as_bytes();
    for i in 0..data.len() {
        if i > 0 && (data[i - 1].is_ascii_digit() || data[i - 1] == b'.') {
            continue;
        }
        let (mut pos, prefix) = if data[i..].starts_with(b"192.168.") {
            (i + 8, 2)
        } else if data[i..].starts_with(b"10.") {
            (i + 3, 3)
        } else if data[i..].starts_with(b"172.") {
            let mut start = i + 4;
            if !parse_octet(data, &mut start) {
                continue;
            }
            let Ok(group) = text[i + 4..start].parse::<u8>() else {
                continue;
            };
            if !(16..=31).contains(&group) || !consume_dot(data, &mut start) {
                continue;
            }
            (start, 2)
        } else {
            continue;
        };
        let mut valid = true;
        for n in 0..prefix {
            if !parse_octet(data, &mut pos) {
                valid = false;
                break;
            }
            if n + 1 != prefix && !consume_dot(data, &mut pos) {
                valid = false;
                break;
            }
        }
        if valid && (pos == data.len() || !(data[pos].is_ascii_digit() || data[pos] == b'.')) {
            return true;
        }
    }
    false
}

/// Return only named findings. Never return or print the private matches.
pub fn guide_findings(text: &str) -> Vec<&'static str> {
    let mut findings = Vec::new();
    if windows_absolute(text) {
        findings.push("windows_absolute_path");
    }
    if user_home(text) {
        findings.push("user_home_path");
    }
    if private_lan(text) {
        findings.push("private_lan_address");
    }
    findings
}

fn tracked_paths(root: &Path) -> Result<Vec<String>> {
    let result = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["ls-files", "-z"])
        .output()
        .context("git ls-files is unavailable")?;
    if !result.status.success() {
        bail!("cannot read tracked file list");
    }
    let mut paths = Vec::new();
    for path in result
        .stdout
        .split(|byte| *byte == 0)
        .filter(|p| !p.is_empty())
    {
        paths.push(
            std::str::from_utf8(path)
                .context("tracked path is not valid UTF-8")?
                .to_owned(),
        );
    }
    Ok(paths)
}

fn git_blob_sha(root: &Path, bytes: &[u8]) -> Result<String> {
    let mut child = Command::new("git")
        .args(["hash-object", "--stdin"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("git hash-object is unavailable")?;
    child
        .stdin
        .take()
        .context("hash-object stdin unavailable")?
        .write_all(bytes)?;
    let result = child.wait_with_output()?;
    if !result.status.success() {
        bail!("git hash-object failed");
    }
    let sha = std::str::from_utf8(&result.stdout)
        .context("invalid hash-object output")?
        .trim();
    if sha.len() != 40 || !sha.as_bytes().iter().all(u8::is_ascii_hexdigit) {
        bail!("invalid git object identifier");
    }
    Ok(sha.to_owned())
}

/// The file is gone from the tree: every version left in history must be a reviewed one.
fn historical_npmrc_is_pinned(root: &Path) -> Result<bool> {
    let result = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["log", "--all", "--no-abbrev", "--raw", "--format=", "--"])
        .arg(PINNED_NATIVE_NPMRC)
        .output()
        .context("git log is unavailable")?;
    ensure!(result.status.success(), "git log failed");
    let text = String::from_utf8(result.stdout).context("invalid git log output")?;
    // :old-mode new-mode old-blob new-blob status<TAB>path
    let blobs: BTreeSet<&str> = text
        .lines()
        .flat_map(|line| line.split_whitespace().skip(2).take(2))
        .filter(|blob| blob.bytes().any(|b| b != b'0'))
        .collect();
    Ok(!blobs.is_empty()
        && blobs
            .iter()
            .all(|blob| [PINNED_NATIVE_NPMRC_SHA, EARLIER_NATIVE_NPMRC_SHA].contains(blob)))
}

fn approved_native_npmrc(root: &Path, rel: &str) -> Result<bool> {
    if rel != PINNED_NATIVE_NPMRC {
        return Ok(false);
    }
    if !root.join(rel).exists() {
        return historical_npmrc_is_pinned(root);
    }
    let bytes = fs::read(root.join(rel)).context("cannot read native npm configuration")?;
    if bytes.len() > 1024 * 1024 {
        return Ok(false);
    }
    if git_blob_sha(root, &bytes)? == PINNED_NATIVE_NPMRC_SHA {
        return Ok(true);
    }
    let mut canonical = Vec::with_capacity(bytes.len());
    let mut cursor = 0;
    while cursor < bytes.len() {
        if bytes[cursor..].starts_with(b"\r\n") {
            canonical.push(b'\n');
            cursor += 2;
        } else {
            canonical.push(bytes[cursor]);
            cursor += 1;
        }
    }
    Ok(git_blob_sha(root, &canonical)? == PINNED_NATIVE_NPMRC_SHA)
}

/// Reports rule identifiers only. Non-zero results must block release.
pub fn verify(root: &Path) -> Result<Vec<String>> {
    let mut findings = Vec::new();
    for rel in tracked_paths(root)? {
        if private_path(&rel) && !approved_native_npmrc(root, &rel)? {
            findings.push(format!("tracked_private_path:{rel}"));
        }
    }
    for guide in PUBLIC_GUIDES {
        let path = root.join(guide);
        if path.is_file() {
            let content = fs::read_to_string(&path)
                .with_context(|| format!("cannot read public guide: {guide}"))?;
            for rule in guide_findings(&content) {
                findings.push(format!("public_guide:{guide}:{rule}"));
            }
        }
    }
    Ok(findings)
}

/// Check filenames touched anywhere in reachable Git history (all refs).
/// This is a PATH audit, not a historical blob-content/credential scan.
/// A former private file must still block publication after deletion.
pub fn verify_history_paths(root: &Path) -> Result<Vec<String>> {
    let result = Command::new("git")
        .arg("-C")
        .arg(root)
        .args([
            "--no-pager",
            "log",
            "--all",
            "--name-only",
            "-z",
            "--format=",
            "--diff-filter=ACMRT",
        ])
        .output()
        .context("git history path inventory unavailable")?;
    if !result.status.success() {
        bail!("cannot inspect Git history paths");
    }
    if result.stdout.len() > 32 * 1024 * 1024 {
        bail!("Git history path inventory too large for bounded audit");
    }
    let mut flagged = BTreeSet::new();
    for raw in result
        .stdout
        .split(|byte| *byte == 0)
        .filter(|p| !p.is_empty())
    {
        let rel = std::str::from_utf8(raw).context("historical path is not valid UTF-8")?;
        // The pinned vendor npmrc exemption is still checked against the
        // current copy; historical contents require a separate blob audit.
        if private_path(rel) && !approved_native_npmrc(root, rel)? {
            flagged.insert(format!("historical_private_path:{rel}"));
        }
    }
    Ok(flagged.into_iter().collect())
}

/// High-confidence signatures only. No match text or surrounding context is
/// ever returned. This does not certify the absence of other credential types.
fn secret_rules() -> &'static [(&'static str, Regex)] {
    static RULES: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    RULES.get_or_init(|| {
        [
            (
                "private_key_pem",
                r"-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----",
            ),
            ("github_classic_token", r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
            (
                "github_fine_grained_token",
                r"\bgithub_pat_[A-Za-z0-9_]{40,}\b",
            ),
            ("aws_access_key_id", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
            ("google_api_key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
            ("openai_api_key", r"\bsk-(?:proj-)?[A-Za-z0-9_-]{25,}\b"),
            ("slack_token", r"\bxox[baprs]-[0-9A-Za-z-]{20,}\b"),
            (
                "database_url_with_password",
                r"(?i)\b(?:mongodb|postgres(?:ql)?|mysql|redis)://[^\s:/@]{1,60}:[^\s@]{8,}@",
            ),
        ]
        .into_iter()
        .map(|(name, expression)| {
            (
                name,
                Regex::new(expression).expect("static secret detector"),
            )
        })
        .collect()
    })
}

fn secret_rule_matches(payload: &[u8]) -> BTreeSet<&'static str> {
    secret_rules()
        .iter()
        .filter_map(|(name, regex)| regex.is_match(payload).then_some(*name))
        .collect()
}

/// One audited upstream TypeScript documentation blob contains a literal
/// example DB URL with the username and password placeholder. The exception
/// is tied to that exact immutable Git blob *and* that single exact match;
/// it does not exempt any other secret shape in the same blob.
fn audited_vendor_placeholder(oid: &str, payload: &[u8]) -> bool {
    const VENDOR_BLOB: &str = "b3b1c24835921d0a579149905366e8e579da0c73";
    if oid != VENDOR_BLOB {
        return false;
    }
    let expected = [b"postgresql://".as_slice(), b"user:", b"password@"].concat();
    let Some((_, regex)) = secret_rules()
        .iter()
        .find(|(name, _)| *name == "database_url_with_password")
    else {
        return false;
    };
    let mut matches = regex.find_iter(payload);
    matches
        .next()
        .is_some_and(|found| found.as_bytes().eq_ignore_ascii_case(&expected))
        && matches.next().is_none()
}

/// Scan actual blob CONTENTS reachable from all refs, including deleted files.
/// Git's own batch protocol avoids one process per object. A hard per-object
/// and total byte cap makes incomplete scans fail closed. Only rule IDs/counts
/// are returned; never expose credential values, paths, or Git object IDs.
pub fn verify_history_secrets(root: &Path) -> Result<Value> {
    const MAX_OBJECTS: usize = 15_000;
    const MAX_BLOB_BYTES: u64 = 4 * 1024 * 1024;
    const MAX_TOTAL_BYTES: u64 = 384 * 1024 * 1024;
    let inventory = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-list", "--objects", "--all", "--no-object-names"])
        .output()
        .context("reachable Git object inventory unavailable")?;
    ensure!(
        inventory.status.success(),
        "cannot enumerate reachable Git objects"
    );
    ensure!(
        inventory.stdout.len() <= MAX_OBJECTS * 41,
        "Git history inventory exceeds limit"
    );
    let identifiers: Vec<String> = std::str::from_utf8(&inventory.stdout)?
        .lines()
        .map(str::to_owned)
        .collect();
    ensure!(
        !identifiers.is_empty() && identifiers.len() <= MAX_OBJECTS,
        "Git history object count outside bounded audit limits"
    );
    ensure!(
        identifiers
            .iter()
            .all(|id| id.len() == 40 && id.bytes().all(|b| b.is_ascii_hexdigit())),
        "Git object identifier invalid or unexpected"
    );

    let mut child = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["cat-file", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("Git batch reader unavailable")?;
    let mut stdin = child.stdin.take().context("Git batch stdin unavailable")?;
    let requests = inventory.stdout;
    let writer = thread::spawn(move || stdin.write_all(&requests));
    let stdout = child
        .stdout
        .take()
        .context("Git batch stdout unavailable")?;
    let mut reader = BufReader::new(stdout);
    let scan = (|| -> Result<Value> {
        let mut scanned_blobs = 0usize;
        let mut scanned_bytes = 0u64;
        let mut counts = BTreeMap::<&'static str, usize>::new();
        let mut audited_examples = 0usize;
        for expected in &identifiers {
            let mut header = String::new();
            ensure!(
                reader.read_line(&mut header)? <= 128,
                "invalid Git batch header length"
            );
            let parts: Vec<&str> = header.split_ascii_whitespace().collect();
            ensure!(
                parts.len() == 3 && parts[0] == expected,
                "Git batch object identity mismatch"
            );
            let size = parts[2]
                .parse::<u64>()
                .context("invalid Git object byte count")?;
            ensure!(
                size <= MAX_BLOB_BYTES,
                "Git historical object exceeds bounded scan size"
            );
            scanned_bytes = scanned_bytes
                .checked_add(size)
                .context("Git audit size overflow")?;
            ensure!(
                scanned_bytes <= MAX_TOTAL_BYTES,
                "Git historical content exceeds audit budget"
            );
            if parts[1] == "blob" {
                let mut payload = vec![0u8; usize::try_from(size)?];
                reader.read_exact(&mut payload)?;
                scanned_blobs += 1;
                for rule in secret_rule_matches(&payload) {
                    if rule == "database_url_with_password"
                        && audited_vendor_placeholder(expected, &payload)
                    {
                        audited_examples += 1;
                    } else {
                        *counts.entry(rule).or_default() += 1;
                    }
                }
            } else {
                ensure!(
                    matches!(parts[1], "commit" | "tree" | "tag"),
                    "unexpected Git object type"
                );
                ensure!(
                    std::io::copy(&mut reader.by_ref().take(size), &mut std::io::sink())? == size,
                    "truncated Git non-blob object"
                );
            }
            let mut ending = [0u8; 1];
            reader.read_exact(&mut ending)?;
            ensure!(ending[0] == b'\n', "invalid Git batch object terminator");
        }
        let findings = counts
            .into_iter()
            .map(|(rule, objects)| json!({"rule":rule,"objects":objects}))
            .collect::<Vec<_>>();
        Ok(json!({
            "schema":"twarok.history_secret_scan.v1",
            "verdict":if findings.is_empty() { "PASS" } else { "HOLD" },
            "reachable_objects": identifiers.len(),
            "blobs_scanned":scanned_blobs,
            "bytes_scanned":scanned_bytes,
            "audited_vendor_examples":audited_examples,
            "findings":findings,
            "note":"Reachable Git blob contents, high-confidence signatures only. Not a full credential discovery guarantee, working-tree-only scan, or unreachable/reflog object scan."
        }))
    })();
    if scan.is_err() {
        let _ = child.kill();
    }
    let status = child.wait().context("Git batch reader did not exit")?;
    writer
        .join()
        .map_err(|_| anyhow::anyhow!("Git batch writer panicked"))??;
    let report = scan?;
    ensure!(status.success(), "Git batch reader failed");
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audited_vendor_exception_is_blob_and_match_specific() {
        let exact = [b"postgresql://".as_slice(), b"user:", b"password@"].concat();
        assert!(audited_vendor_placeholder(
            "b3b1c24835921d0a579149905366e8e579da0c73",
            &exact
        ));
        assert!(!audited_vendor_placeholder(&"0".repeat(40), &exact));
        let altered = [exact.clone(), b" ".to_vec(), exact].concat();
        assert!(!audited_vendor_placeholder(
            "b3b1c24835921d0a579149905366e8e579da0c73",
            &altered
        ));
    }

    #[test]
    fn private_and_safe_paths_match_legacy_cases() {
        for path in [
            "UpStream/.claude/settings.local.json",
            "settings.local.json",
            ".env",
            "local_settings.py",
            "configs/credentials.json",
            "data/.env.production",
            ".ssh/id_rsa",
            "work/.venv/lib/foo.py",
            "certs/server.pem",
            PINNED_NATIVE_NPMRC,
        ] {
            assert!(private_path(path), "{path}");
        }
        for path in [
            "engine/native/common/ks-planner.cpp",
            "engine/source-lock.json",
            "Cargo.lock",
            "Cargo.toml",
            ".env.example",
            ".env.sample",
            "scripts/test_verify_repository_privacy.py",
            "assets/brand/logo.png",
        ] {
            assert!(!private_path(path), "{path}");
        }
    }

    #[test]
    fn sensitive_docs_are_flagged_without_printing_values() {
        for (text, rule) in [
            (
                "some example path C:\\Example\\Models",
                "windows_absolute_path",
            ),
            ("a developer path /home/example/private", "user_home_path"),
            ("ssh to 192.168.7.42", "private_lan_address"),
            ("ssh to 172.16.2.20", "private_lan_address"),
            ("ssh to 10.2.3.4", "private_lan_address"),
        ] {
            assert!(guide_findings(text).contains(&rule), "{rule}");
            assert!(!guide_findings(text).contains(&text));
        }
    }

    #[test]
    fn portable_examples_do_not_trigger_false_positives() {
        for text in [
            "twarok --model path/to/model.gguf",
            "127.0.0.1:8080",
            "model path: /tmp/test.gguf",
            "example address 192.0.2.74",
            "host: localhost; upstream port: 8098",
        ] {
            assert!(guide_findings(text).is_empty(), "{text}");
        }
    }

    #[test]
    fn boundaries_and_crlf_normalisation() {
        assert!(!windows_absolute("abcC:\\models"));
        assert!(windows_absolute(" X:/models"));
        assert!(!user_home("//home/test"));
        assert!(user_home(" /Users/test"));
        assert!(!private_lan("110.1.2.3"));
        assert!(!private_lan("192.168.1.2345"));
        assert!(!private_lan("172.15.0.4"));
        assert!(private_lan("172.31.255.255"));
        assert!(!private_lan("192.168.1.2.3"));
        assert!(!private_path(".env.example"));
    }

    #[test]
    fn locked_native_npmrc_is_accepted_in_real_checkout() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        if root.join(PINNED_NATIVE_NPMRC).is_file() {
            assert!(approved_native_npmrc(root, PINNED_NATIVE_NPMRC).unwrap());
        } else {
            // Upstream removed tools/ui/.npmrc; absence must not fail and must not match unapproved files.
            assert!(!approved_native_npmrc(root, "another/.npmrc").unwrap());
        }
    }

    #[test]
    fn end_to_end_tracked_private_paths_and_guide_patterns_fail_closed() {
        let root =
            std::env::temp_dir().join(format!("twarok-privacy-git-fixture-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let init = Command::new("git")
            .args(["init", "-q"])
            .current_dir(&root)
            .status()
            .unwrap();
        assert!(init.success());
        fs::write(root.join(".env"), "secret fixture").unwrap();
        fs::write(
            root.join("README.md"),
            "Portable example /tmp/work\nRemote host 10.3.4.5\n",
        )
        .unwrap();
        assert!(Command::new("git")
            .args(["add", "-f", "--", ".env", "README.md"])
            .current_dir(&root)
            .status()
            .unwrap()
            .success());
        let findings = verify(&root).unwrap();
        assert!(findings.contains(&"tracked_private_path:.env".to_string()));
        assert!(findings.contains(&"public_guide:README.md:private_lan_address".to_string()));
        assert_eq!(findings.len(), 2);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn modified_native_npmrc_is_rejected_without_exemption() {
        let path = std::env::temp_dir().join(format!("twarok-privacy-{}", std::process::id()));
        fs::create_dir_all(path.join("engine/native/tools/ui")).unwrap();
        fs::write(
            path.join(PINNED_NATIVE_NPMRC),
            b"engine-strict=true\n_authToken=unsafe\n",
        )
        .unwrap();
        assert!(!approved_native_npmrc(&path, PINNED_NATIVE_NPMRC).unwrap());
        assert!(!approved_native_npmrc(&path, "another/.npmrc").unwrap());
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn deleted_private_path_remains_blocked_by_opt_in_history_gate() {
        let root = std::env::temp_dir().join(format!(
            "twarok-privacy-history-fixture-{}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let git = |args: &[&str]| {
            let result = Command::new("git")
                .args(args)
                .current_dir(&root)
                .output()
                .unwrap();
            assert!(result.status.success(), "Git history fixture failed");
        };
        git(&["init", "-q"]);
        fs::write(root.join("secrets.json"), "private fixture").unwrap();
        let synthetic = format!("{}-{}", "sk", "A".repeat(40));
        fs::write(root.join("notes.txt"), &synthetic).unwrap();
        git(&["add", "--", "secrets.json", "notes.txt"]);
        git(&[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "add",
        ]);
        fs::remove_file(root.join("secrets.json")).unwrap();
        fs::remove_file(root.join("notes.txt")).unwrap();
        git(&["add", "-u"]);
        git(&[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "delete",
        ]);
        assert!(verify(&root).unwrap().is_empty());
        assert_eq!(
            verify_history_paths(&root).unwrap(),
            ["historical_private_path:secrets.json"]
        );
        let receipt = verify_history_secrets(&root).unwrap();
        assert_eq!(receipt["verdict"], "HOLD");
        assert_eq!(receipt["findings"][0]["rule"], "openai_api_key");
        assert_eq!(receipt["findings"][0]["objects"], 1);
        assert!(!receipt.to_string().contains(&synthetic));
        fs::remove_dir_all(root).unwrap();
    }
}
