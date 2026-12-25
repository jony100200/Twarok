//! Rust-native, model-free verifier for the pinned KS llama.cpp source snapshot.
//! Mirrors the locked Python source-integrity and parity acceptance contracts.
//! Never launches a model, imports native source or mutates verified files.
use anyhow::{bail, ensure, Context, Result};
use regex::{Regex, RegexSet};
use ring::digest::{self, Context as DigestContext, SHA1_FOR_LEGACY_USE_ONLY, SHA256};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

pub(crate) const MAX_FILES: usize = 8_000;
pub(crate) const MAX_FILE_BYTES: u64 = 8 * 1024 * 1024;
pub(crate) const MAX_SOURCE_BYTES: u64 = 160 * 1024 * 1024;
const REQUIRED: &[&str] = &[
    "CMakeLists.txt",
    "cmake/common.cmake",
    "common/CMakeLists.txt",
    "ggml/CMakeLists.txt",
    "ggml/include/ggml.h",
    "include/llama.h",
    "src/CMakeLists.txt",
    "tools/server/CMakeLists.txt",
];
const ROOT_FILES: &[&str] = &[
    "CMakeLists.txt",
    "CMakePresets.json",
    "Makefile",
    "LICENSE",
    "AUTHORS",
    "build-xcframework.sh",
];
const ROOT_DIRS: &[&str] = &[
    "app",
    "cmake",
    "common",
    "conversion",
    "examples",
    "ggml",
    "gguf-py",
    "grammars",
    "include",
    "pocs",
    "src",
    "tests",
    "tools",
    "vendor",
];
const BUILD_SCRIPTS: &[&str] = &["scripts/connect-download.cmake", "scripts/ui-assets.cmake"];
const OVERRIDE_FILES: &[&str] = &["common/ks-planner.h", "tests/test-ks-planner.cpp"];

fn hex(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(ALPHABET[(byte >> 4) as usize] as char);
        out.push(ALPHABET[(byte & 15) as usize] as char);
    }
    out
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    hex(digest::digest(&SHA256, bytes).as_ref())
}

pub(crate) fn git_blob_sha(payload: &[u8]) -> String {
    let mut context = DigestContext::new(&SHA1_FOR_LEGACY_USE_ONLY);
    context.update(format!("blob {}\0", payload.len()).as_bytes());
    context.update(payload);
    hex(context.finish().as_ref())
}

fn lf_bytes(bytes: &[u8]) -> Vec<u8> {
    bytes
        .split(|b| *b == b'\n')
        .enumerate()
        .flat_map(|(i, piece)| {
            let mut out = Vec::with_capacity(piece.len() + 1);
            if i > 0 {
                out.push(b'\n');
            }
            if piece.last() == Some(&b'\r') {
                out.extend_from_slice(&piece[..piece.len() - 1]);
            } else {
                out.extend_from_slice(piece);
            }
            out
        })
        .collect()
}

fn crlf_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for byte in bytes {
        if *byte == b'\n' {
            out.extend_from_slice(b"\r\n");
        } else {
            out.push(*byte);
        }
    }
    out
}

/// The lock accepts exactly LF or CRLF JSON checkout projections.
pub fn lock_hash_matches(bytes: &[u8], expected: &str) -> bool {
    let canonical = lf_bytes(bytes);
    sha256_hex(&canonical) == expected || sha256_hex(&crlf_bytes(&canonical)) == expected
}

/// Returns canonical original Git blob bytes, allowing an exact checkout CRLF projection.
pub(crate) fn pinned_bytes<'a>(
    name: &str,
    bytes: &'a [u8],
    expected: &str,
) -> Result<std::borrow::Cow<'a, [u8]>> {
    if git_blob_sha(bytes) == expected {
        return Ok(std::borrow::Cow::Borrowed(bytes));
    }
    if bytes.windows(2).any(|w| w == b"\r\n") {
        let canonical = lf_bytes(bytes);
        if git_blob_sha(&canonical) == expected {
            return Ok(std::borrow::Cow::Owned(canonical));
        }
    }
    bail!("pinned native source byte mismatch: {name}")
}

fn valid_sha1(s: &str) -> bool {
    s.len() == 40
        && s.bytes()
            .all(|x| x.is_ascii_hexdigit() && !x.is_ascii_uppercase())
}

pub(crate) fn valid_rel_name(name: &str) -> bool {
    let parts: Vec<&str> = name.split('/').collect();
    if name.is_empty()
        || name.starts_with('/')
        || name.contains('\\')
        || parts
            .iter()
            .any(|p| p.is_empty() || *p == ".." || *p == ".")
    {
        return false;
    }
    if BUILD_SCRIPTS.contains(&name) {
        return true;
    }
    if parts.len() == 1 {
        ROOT_FILES.contains(&name)
    } else {
        ROOT_DIRS.contains(&parts[0])
    }
}

pub(crate) fn str_field<'a>(value: &'a Value, field: &str) -> Result<&'a str> {
    value
        .get(field)
        .and_then(Value::as_str)
        .with_context(|| format!("missing or invalid {field}"))
}

pub(crate) fn usize_field(value: &Value, field: &str) -> Result<usize> {
    value
        .get(field)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .with_context(|| format!("missing or invalid {field}"))
}

#[derive(Clone)]
pub(crate) struct LockedFile {
    pub(crate) blob: String,
    pub(crate) len: u64,
    pub(crate) mode: String,
}

pub(crate) struct SourceLock {
    pub(crate) raw: Vec<u8>,
    pub(crate) commit: String,
    pub(crate) files: BTreeMap<String, LockedFile>,
    pub(crate) overrides: BTreeMap<String, String>,
    pub(crate) functional_overrides: BTreeMap<String, String>,
}

impl SourceLock {
    pub(crate) fn approved_blob(&self, name: &str) -> &String {
        self.functional_overrides
            .get(name)
            .or_else(|| self.overrides.get(name))
            .unwrap_or(&self.files[name].blob)
    }

    fn is_overridden(&self, name: &str) -> bool {
        self.overrides.contains_key(name) || self.functional_overrides.contains_key(name)
    }
}

pub(crate) fn read_lock(path: &Path) -> Result<SourceLock> {
    let raw = fs::read(path).context("reading native source lock")?;
    ensure!(
        raw.len() <= 4 * 1024 * 1024,
        "native source lock is oversized"
    );
    let lock: Value = serde_json::from_slice(&raw).context("invalid native source lock JSON")?;
    ensure!(
        str_field(&lock, "schema")? == "twarok.native_source_lock.v1",
        "unsupported source lock schema"
    );
    let commit = str_field(&lock, "source_commit")?.to_owned();
    ensure!(valid_sha1(&commit), "invalid locked commit");
    ensure!(
        valid_sha1(str_field(&lock, "source_tree_sha")?),
        "invalid locked tree SHA"
    );
    let entries = lock
        .get("files")
        .and_then(Value::as_array)
        .context("missing source entries")?;
    ensure!(
        entries.len() == usize_field(&lock, "source_files_count")?,
        "source lock count mismatch"
    );
    ensure!(
        (REQUIRED.len()..=MAX_FILES).contains(&entries.len()),
        "unsafe source lock count"
    );
    let mut files = BTreeMap::new();
    let mut bytes = 0u64;
    for entry in entries {
        let row = entry.as_array().context("malformed locked file")?;
        ensure!(row.len() == 4, "malformed lock entry");
        let name = row[0].as_str().context("invalid locked filename")?;
        ensure!(
            valid_rel_name(name) && name != "tools/ui/.env.example",
            "unsafe locked source path"
        );
        let blob = row[1].as_str().context("invalid locked blob")?;
        ensure!(valid_sha1(blob), "invalid locked Git blob");
        let len = row[2].as_u64().context("invalid locked length")?;
        ensure!(len <= MAX_FILE_BYTES, "oversized locked source file");
        ensure!(
            matches!(row[3].as_str(), Some("100644" | "100755")),
            "unsafe locked file mode"
        );
        bytes = bytes.checked_add(len).context("source length overflow")?;
        ensure!(
            files
                .insert(
                    name.to_owned(),
                    LockedFile {
                        blob: blob.to_owned(),
                        len,
                        mode: row[3]
                            .as_str()
                            .context("locked file mode invalid")?
                            .to_owned()
                    }
                )
                .is_none(),
            "duplicate locked native file"
        );
    }
    ensure!(
        bytes <= MAX_SOURCE_BYTES
            && bytes
                == lock
                    .get("source_files_bytes")
                    .and_then(Value::as_u64)
                    .context("missing source total bytes")?,
        "source lock total bytes mismatch"
    );
    for path in REQUIRED {
        ensure!(
            files.contains_key(*path),
            "source lock lacks required build file: {path}"
        );
    }
    let source_overrides = lock
        .get("audited_overrides")
        .and_then(Value::as_object)
        .context("source lock has no audited overrides")?;
    ensure!(
        source_overrides.len() == OVERRIDE_FILES.len(),
        "override count mismatch"
    );
    let mut overrides = BTreeMap::new();
    for &name in OVERRIDE_FILES {
        let blob = source_overrides
            .get(name)
            .and_then(Value::as_str)
            .context("missing required override")?;
        ensure!(
            valid_sha1(blob) && files.contains_key(name),
            "invalid locked privacy override"
        );
        overrides.insert(name.to_owned(), blob.to_owned());
    }
    let mut functional_overrides = BTreeMap::new();
    if let Some(value) = lock.get("functional_overrides") {
        let entries = value.as_object().context("invalid functional overrides")?;
        for (name, sha) in entries {
            let sha = sha.as_str().context("invalid functional override SHA")?;
            ensure!(
                name == "ggml/src/ggml-sycl/ggml-sycl.cpp"
                    && files.contains_key(name)
                    && !overrides.contains_key(name)
                    && valid_sha1(sha)
                    && sha != files[name].blob,
                "unapproved native functional override"
            );
            functional_overrides.insert(name.clone(), sha.to_owned());
        }
    }
    Ok(SourceLock {
        raw,
        commit,
        files,
        overrides,
        functional_overrides,
    })
}

const SOURCE_PRIVACY_PATTERNS: [&str; 5] = [
    r"(?i)\b[A-Z]:[\\/](?:Users|KSAppDev|GitHUB|LMStudio|Desktop)\b",
    r"192\.168\.\d{1,3}\.\d{1,3}\b",
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
    r"/home/[^\s/]+/",
    r#"(?i)(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*["'][^"']{12,}["']"#,
];

fn audit_patterns() -> &'static [Regex] {
    static PATTERNS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        SOURCE_PRIVACY_PATTERNS
            .iter()
            .map(|pattern| Regex::new(pattern).expect("static regex pattern"))
            .collect()
    })
}

fn audit_set() -> &'static RegexSet {
    static SET: OnceLock<RegexSet> = OnceLock::new();
    SET.get_or_init(|| RegexSet::new(SOURCE_PRIVACY_PATTERNS).expect("static privacy set"))
}

fn safe_source_markers(name: &str) -> &'static [&'static str] {
    match name {
        "tests/test-chat.cpp" => &["/home/user/development/exllamav3"],
        "tools/rpc/README.md" => &["192.168.88.10:50052", "192.168.88.11:50052"],
        "tools/server/README.md" => &["sk-no-key-required", "/home/user/models"],
        "tools/server/tests/unit/test_basic.py" => &["test-multiple-addresses"],
        "tools/server/tests/unit/test_router.py" => &["sk-router-secret"],
        "tools/server/tests/unit/test_service.py" => &["test-router-key"],
        "tools/server/tests/unit/test_security.py" => &["sk-this-is-the-secret-key"],
        "tools/ui/src/lib/utils/url.ts" => &["'192.168.1.1'               -> null"],
        "tools/ui/tests/client/exec-shell-command-streaming.svelte.test.ts" => {
            &["/home/user/project"]
        }
        "tools/ui/tests/client/ui-settings-sync.svelte.test.ts" => {
            &["'sk-user-key'", "'admin-placeholder'"]
        }
        "tools/ui/tests/unit/hf-helpers.test.ts" => &["/home/u/.cache/llama.cpp"],
        "tools/ui/tests/unit/mention-badge.test.ts" => &["/home/user/src/main.rs"],
        "tools/ui/tests/unit/uri-template.test.ts" => &["file:///home/user/doc.txt"],
        "tools/ui/tests/unit/working-directory.test.ts" => &["/home/al/"],
        "vendor/cpp-httplib/httplib.cpp" => &["\"10.0.0.0/\""],
        "vendor/cpp-httplib/httplib.h" => &["\"10.0.0.0/8\""],
        "vendor/miniaudio/miniaudio.h" => &["10.3.1.1. Linear Resampling"],
        _ => &[],
    }
}

pub(crate) fn native_privacy_check(name: &str, payload: &[u8]) -> Result<()> {
    let text =
        std::str::from_utf8(payload).with_context(|| format!("source encoding invalid: {name}"))?;
    let marker = safe_source_markers(name);
    for (line_index, line) in text.lines().enumerate() {
        // Only exact inherited negative-network test fixtures are exempt.
        if name == "tools/server/tests/unit/test_proxy.py"
            && matches!(
                line.trim(),
                "\"http://10.0.0.1/\"," | "\"http://192.168.1.1/\","
            )
        {
            continue;
        }
        // The pinned server's SSRF guard documents a standard private CIDR,
        // not a machine address. Exempt only that exact trailing comment.
        let line = if name == "tools/server/server-common.cpp" {
            line.trim_end()
                .strip_suffix("// 192.168.0.0/16")
                .unwrap_or(line)
        } else {
            line
        };
        // One compiled DFA prefilter avoids five separate searches for the
        // overwhelming majority of ordinary source lines, with no heuristics.
        if !audit_set().is_match(line) {
            continue;
        }
        let mut flagged = false;
        for (i, regex) in audit_patterns().iter().enumerate() {
            for found in regex.find_iter(line) {
                if matches!(i, 1 | 2)
                    && found.start() > 0
                    && line.as_bytes()[found.start() - 1].is_ascii_digit()
                {
                    continue;
                }
                flagged = true;
                break;
            }
            if flagged {
                break;
            }
        }
        if flagged && !marker.iter().any(|example| line.contains(example)) {
            bail!(
                "native source privacy review required: {name}:{}",
                line_index + 1
            );
        }
    }
    Ok(())
}

fn read_native_files(base: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let mut out = BTreeMap::new();
    let mut work = vec![base.to_path_buf()];
    while let Some(dir) = work.pop() {
        for entry in fs::read_dir(&dir)
            .with_context(|| format!("cannot read native directory: {}", dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            let ty = entry.file_type()?;
            ensure!(!ty.is_symlink(), "native directory contains symlink");
            if ty.is_dir() {
                work.push(path);
                continue;
            }
            ensure!(
                ty.is_file(),
                "native inventory contains unsupported file type"
            );
            let relative = path
                .strip_prefix(base)?
                .to_str()
                .context("native file path is not UTF8")?
                .replace('\\', "/");
            ensure!(valid_rel_name(&relative), "invalid native source path");
            ensure!(
                out.insert(relative, path).is_none(),
                "duplicate native source path"
            );
            ensure!(
                out.len() <= MAX_FILES,
                "native source inventory exceeds file cap"
            );
        }
    }
    Ok(out)
}

struct VerifiedSource {
    lock: SourceLock,
    report: Value,
    imported: BTreeSet<String>,
    complete: bool,
}

fn check(root: &Path) -> Result<VerifiedSource> {
    let engine = root.join("engine");
    let lock = read_lock(&engine.join("source-lock.json"))?;
    let manifest_bytes =
        fs::read(engine.join("source-manifest.json")).context("cannot read source manifest")?;
    ensure!(
        manifest_bytes.len() <= 4 * 1024 * 1024,
        "source manifest is oversized"
    );
    let manifest: Value =
        serde_json::from_slice(&manifest_bytes).context("invalid source manifest")?;
    let count = usize_field(&manifest, "imported_file_count")?;
    ensure!(
        count > 0 && count <= lock.files.len(),
        "source manifest file count unsafe"
    );
    let files = read_native_files(&engine.join("native"))?;
    ensure!(
        files.len() == count,
        "native file count differs from manifest"
    );
    let imported: BTreeSet<String> = files.keys().cloned().collect();
    let source: BTreeSet<String> = lock.files.keys().cloned().collect();
    ensure!(
        imported.is_subset(&source),
        "native source contains unlocked paths"
    );
    ensure!(
        str_field(&manifest, "source_commit")? == lock.commit,
        "source manifest pin mismatch"
    );
    let schema = str_field(&manifest, "schema")?;
    let (report, complete) = if schema == "twarok.native_source_snapshot.v1" {
        let list = manifest
            .get("files")
            .and_then(Value::as_array)
            .context("incomplete partial manifest")?;
        ensure!(list.len() == count, "partial manifest count mismatch");
        let mut recorded = BTreeSet::new();
        for item in list {
            let name = str_field(item, "path")?;
            ensure!(
                recorded.insert(name.to_owned()),
                "duplicate partial snapshot entry"
            );
        }
        ensure!(
            recorded == imported,
            "partial source inventory differs from files"
        );
        let overrides = manifest
            .get("changed_from_upstream")
            .and_then(Value::as_array)
            .context("missing partial source overrides")?;
        let mut changed = BTreeSet::new();
        for o in overrides {
            ensure!(
                changed.insert(str_field(o, "path")?.to_owned()),
                "duplicate changed override"
            );
        }
        ensure!(
            changed == lock.overrides.keys().cloned().collect(),
            "partial privacy override set mismatch"
        );
        let mut verified_exact = 0usize;
        for item in list {
            let name = str_field(item, "path")?;
            ensure!(
                str_field(item, "source_blob_sha")? == lock.files[name].blob,
                "partial source blob disagrees with locked fork"
            );
            let bytes = fs::read(&files[name])?;
            native_privacy_check(name, &bytes)?;
            let expected = lock.approved_blob(name);
            let canonical = pinned_bytes(name, &bytes, expected)?;
            if !lock.is_overridden(name) {
                ensure!(
                    canonical.len() as u64 == lock.files[name].len,
                    "partial source length mismatch"
                );
            }
            if !lock.is_overridden(name) {
                verified_exact += 1;
            }
        }
        (
            json!({
                "schema":"twarok.source_integrity_check.v2", "status":"PASS",
                "source_status":str_field(&manifest,"status")?, "source_commit":lock.commit,
                "imported_file_count":count, "locked_native_source_file_count":lock.files.len(),
                "byte_identical_source_blobs":verified_exact,
                "documented_privacy_overrides":lock.overrides.len(),
                "documented_functional_overrides":lock.functional_overrides.len(),
                "source_complete":false, "native_build":"NOT_RUN"
            }),
            false,
        )
    } else {
        ensure!(
            schema == "twarok.native_source_snapshot.v2",
            "unknown native source manifest schema"
        );
        ensure!(
            count == lock.files.len() && imported == source,
            "full native source inventory incomplete"
        );
        let expected_functional: Vec<_> = lock.functional_overrides.keys().cloned().collect();
        ensure!(
            manifest
                .get("preserved_functional_overrides")
                .cloned()
                .unwrap_or_else(|| json!([]))
                == json!(expected_functional),
            "functional override inventory differs from manifest"
        );
        ensure!(
            lock_hash_matches(&lock.raw, str_field(&manifest, "source_lock_sha256")?),
            "source lock digest differs from manifest"
        );
        let mut accumulated = DigestContext::new(&SHA256);
        let mut total = 0u64;
        for (name, path) in &files {
            let bytes =
                fs::read(path).with_context(|| format!("cannot read native file: {name}"))?;
            ensure!(
                bytes.len() as u64 <= MAX_FILE_BYTES,
                "oversized native source file"
            );
            native_privacy_check(name, &bytes)?;
            let expected = lock.approved_blob(name);
            let canonical = pinned_bytes(name, &bytes, expected)?;
            if !lock.is_overridden(name) {
                ensure!(
                    canonical.len() as u64 == lock.files[name].len,
                    "locked native file length mismatch"
                );
            }
            accumulated.update(name.as_bytes());
            accumulated.update(&[0]);
            accumulated.update(digest::digest(&SHA256, &canonical).as_ref());
            total = total
                .checked_add(canonical.len() as u64)
                .context("native length overflow")?;
            ensure!(
                total <= MAX_SOURCE_BYTES,
                "native snapshot exceeds source budget"
            );
        }
        ensure!(
            hex(accumulated.finish().as_ref()) == str_field(&manifest, "content_manifest_sha256")?
                && total
                    == manifest
                        .get("imported_bytes")
                        .and_then(Value::as_u64)
                        .context("invalid imported byte count")?,
            "native content digest or byte count differs from locked manifest"
        );
        (
            json!({
                "schema":"twarok.source_integrity_check.v2", "status":"PASS",
                "source_status":str_field(&manifest,"status")?, "source_commit":lock.commit,
                "imported_file_count":count, "source_digest_verified":true,
                "pinned_original_or_audited_override_verified":count,
                "source_complete":true, "native_build":"NOT_RUN"
            }),
            true,
        )
    };
    Ok(VerifiedSource {
        lock,
        report,
        imported,
        complete,
    })
}

pub fn snapshot_report(root: &Path) -> Result<Value> {
    Ok(check(root)?.report)
}

pub fn parity_report(root: &Path) -> Result<Value> {
    let result = check(root)?;
    let locked: BTreeSet<_> = result.lock.files.keys().cloned().collect();
    let missing = locked.difference(&result.imported).count();
    let extra = result.imported.difference(&locked).count();
    let overrides = result
        .lock
        .overrides
        .keys()
        .filter(|name| result.imported.contains(*name))
        .count();
    let functional_overrides = result
        .lock
        .functional_overrides
        .keys()
        .filter(|name| result.imported.contains(*name))
        .count();
    let exact = result.imported.len() - overrides - functional_overrides;
    let complete = missing == 0 && extra == 0 && result.complete;
    Ok(json!({
        "schema":"twarok.native_parity_report.v1",
        "source_commit":result.lock.commit,
        "source_scope":"portable native inference source and build inputs",
        "source_parity":if complete {"PASS"} else {"INCOMPLETE"},
        "native_build_parity":"NOT_RUN", "model_output_parity":"NOT_RUN",
        "intel_sycl_parity":"NOT_RUN", "cuda_parity":"NOT_RUN", "vulkan_parity":"NOT_RUN",
        "native_source_expected":locked.len(),
        "native_source_imported":result.imported.len(),
        "native_source_byte_identical":exact,
        "audited_privacy_overrides":overrides,
        "audited_functional_overrides":functional_overrides,
        "native_source_missing":missing,
        "native_source_extra":extra,
        "source_digest_verification":result.report["status"],
        "engine_standalone_build_ready":complete,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha_and_git_blob_fixtures_match_known_values() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            git_blob_sha(b"test\n"),
            "9daeafb9864cf43055ae93beb0afd6c7d144bfa4"
        );
    }

    #[test]
    fn exact_lf_crlf_projection_only() {
        let lf = b"line one\nline two\n";
        let crlf = b"line one\r\nline two\r\n";
        assert_eq!(
            pinned_bytes("fixture.cpp", crlf, &git_blob_sha(lf))
                .unwrap()
                .as_ref(),
            lf
        );
        assert_eq!(
            pinned_bytes("fixture.cpp", lf, &git_blob_sha(lf))
                .unwrap()
                .as_ref(),
            lf
        );
        assert!(
            pinned_bytes("fixture.cpp", b"changed\r\nline two\r\n", &git_blob_sha(lf)).is_err()
        );
        assert!(lock_hash_matches(lf, &sha256_hex(crlf)));
        assert!(lock_hash_matches(crlf, &sha256_hex(lf)));
        assert!(!lock_hash_matches(b"changed", &sha256_hex(lf)));
    }

    #[test]
    fn locked_path_and_override_contract() {
        assert!(valid_rel_name("ggml/include/ggml.h"));
        assert!(valid_rel_name("scripts/connect-download.cmake"));
        assert!(!valid_rel_name("../src/escape.cpp"));
        assert!(valid_rel_name("tools/ui/.env.example")); // explicitly denied by read_lock
    }

    #[test]
    fn privacy_audit_rejects_unapproved_source_data() {
        let proxy_fixture = "tools/server/tests/unit/test_proxy.py";
        assert!(native_privacy_check(proxy_fixture, b"    \"http://10.0.0.1/\",").is_ok());
        assert!(native_privacy_check(proxy_fixture, b"    \"http://192.168.1.1/\",").is_ok());
        assert!(native_privacy_check(proxy_fixture, b"    \"http://10.0.0.2/\",").is_err());
        assert!(native_privacy_check(
            proxy_fixture,
            b"    \"http://10.0.0.1/\", \"http://10.0.0.2/\","
        )
        .is_err());
        let name = "tools/server/server-common.cpp";
        assert!(native_privacy_check(name, b"guard(); // 192.168.0.0/16").is_ok());
        assert!(
            native_privacy_check(name, b"connect(\"192.168.3.7\"); // 192.168.0.0/16").is_err()
        );
        assert!(native_privacy_check("other.cpp", b"// 192.168.0.0/16").is_err());
        assert!(
            native_privacy_check("common/unknown.cpp", b"password = \"12345678901234567\"")
                .is_err()
        );
        assert!(native_privacy_check(
            "common/unknown.cpp",
            b"static const char* p=\"/home/admin/secret\";"
        )
        .is_err());
        assert!(
            native_privacy_check("tools/rpc/README.md", b"connect 192.168.88.10:50052").is_ok()
        );
        assert!(
            native_privacy_check("tools/rpc/README.md", b"connect 192.168.77.9:50052").is_err()
        );
        assert!(native_privacy_check(
            "tools/ui/tests/unit/working-directory.test.ts",
            b"/home/al/"
        )
        .is_ok());
    }

    #[test]
    fn partial_manifest_and_tampered_snapshot_fail_closed() {
        let source_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = std::env::temp_dir().join(format!(
            "twarok-native-integrity-fixture-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let native = root.join("engine/native");
        fs::create_dir_all(&native).unwrap();
        fs::copy(
            source_root.join("engine/source-lock.json"),
            root.join("engine/source-lock.json"),
        )
        .unwrap();
        let original = fs::read(source_root.join("engine/native/CMakeLists.txt")).unwrap();
        fs::write(native.join("CMakeLists.txt"), &original).unwrap();
        let lock = read_lock(&root.join("engine/source-lock.json")).unwrap();
        let manifest = json!({
            "schema":"twarok.native_source_snapshot.v1",
            "status":"native_source_partial",
            "source_commit":lock.commit,
            "imported_file_count":1,
            "files":[{"path":"CMakeLists.txt","source_blob_sha":lock.files["CMakeLists.txt"].blob}],
            "changed_from_upstream":[
                {"path":"common/ks-planner.h"},
                {"path":"tests/test-ks-planner.cpp"}
            ]
        });
        fs::write(
            root.join("engine/source-manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let verified = snapshot_report(&root).unwrap();
        assert_eq!(verified["status"], "PASS");
        assert_eq!(verified["source_complete"], false);
        let parity = parity_report(&root).unwrap();
        assert_eq!(parity["source_parity"], "INCOMPLETE");
        assert_eq!(parity["native_source_missing"], 3202);

        fs::write(native.join("CMakeLists.txt"), b"tampered source\n").unwrap();
        assert!(snapshot_report(&root).is_err());

        fs::write(native.join("CMakeLists.txt"), &original).unwrap();
        let mut bad_lock: Value =
            serde_json::from_slice(&fs::read(root.join("engine/source-lock.json")).unwrap())
                .unwrap();
        bad_lock["schema"] = json!("unsupported");
        fs::write(
            root.join("engine/source-lock.json"),
            serde_json::to_vec(&bad_lock).unwrap(),
        )
        .unwrap();
        assert!(snapshot_report(&root).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn lock_rejects_wrong_schema_and_cannot_skip_inventory() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let lock = read_lock(&root.join("engine/source-lock.json")).unwrap();
        assert_eq!(lock.files.len(), 3203);
        assert_eq!(lock.overrides.len(), 2);
        assert_eq!(lock.functional_overrides.len(), 0);
        assert_eq!(lock.commit.len(), 40);
    }
}
