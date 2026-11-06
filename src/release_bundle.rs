//! Offline, deterministic release ZIP creation and read-only verification.
//!
//! This ports the existing Python packager without building, loading or
//! launching executables. File hashes attest archive content, not provenance,
//! hardware compatibility or native inference correctness.
use anyhow::{bail, ensure, Context, Result};
use regex::Regex;
use ring::digest::{Context as HashContext, SHA256};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};
use zip::{write::SimpleFileOptions, CompressionMethod, DateTime, ZipArchive, ZipWriter};

const MAX_BINARY: u64 = 512 * 1024 * 1024;
const MAX_UNCOMPRESSED: u64 = 768 * 1024 * 1024;
const MAX_MANIFEST: u64 = 4 * 1024 * 1024;
const MAX_MEMBERS: usize = 128;

fn library_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:lib)?(?:ggml|llama|mtmd)(?:[-_][a-z0-9_-]+)?(?:\.so(?:\.\d+)*|\.dll|\.dylib)$")
            .expect("static native library pattern")
    })
}
fn runtime_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:sycl\d+|mkl_[a-z0-9_]+(?:\.\d+)?|dnnl|tbb\d*|svml_dispmd|libmmd|libiomp5md|ur_[a-z0-9_]+|pi_[a-z0-9_]+|umf|libhwloc-\d+|msvcp140|vcomp140|vcruntime140|vcruntime140_1)\.dll$")
            .expect("static vendor library pattern")
    })
}
fn windows_app_local_runtime(name: &str) -> bool {
    [
        "msvcp140.dll",
        "vcomp140.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    ]
    .iter()
    .any(|allowed| name.eq_ignore_ascii_case(allowed))
}
fn version_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][a-zA-Z0-9.-]+)?$")
            .expect("static version pattern")
    })
}
fn revision_ok(s: &str) -> bool {
    s.len() == 40
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
fn platform_suffix(platform: &str) -> Result<&'static str> {
    match platform {
        "windows-x86_64" => Ok(".exe"),
        "linux-x86_64" => Ok(""),
        _ => bail!("unsupported release target platform"),
    }
}
fn validate_variant(s: &str) -> Result<()> {
    ensure!(
        matches!(s, "cpu" | "vulkan" | "sycl" | "cuda"),
        "invalid engine variant"
    );
    Ok(())
}
fn hash(data: &[u8]) -> String {
    use ring::digest::digest;
    hex(digest(&SHA256, data).as_ref())
}
fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 15) as usize] as char);
    }
    output
}
fn hash_stream<R: Read>(reader: &mut R, max: u64) -> Result<(String, u64)> {
    let mut context = HashContext::new(&SHA256);
    let mut total = 0u64;
    let mut buf = [0u8; 65_536];
    loop {
        let n = reader
            .read(&mut buf)
            .context("cannot read release archive/file bytes")?;
        if n == 0 {
            break;
        }
        total = total.checked_add(n as u64).context("length overflow")?;
        ensure!(total <= max, "release file exceeds size limit");
        context.update(&buf[..n]);
    }
    Ok((hex(context.finish().as_ref()), total))
}
fn valid_name(name: &str) -> bool {
    if name.is_empty()
        || name.starts_with('/')
        || name.contains('\\')
        || name
            .split('/')
            .any(|p| p.is_empty() || p == "." || p == "..")
    {
        return false;
    }
    name == "README.txt"
        || name == "MANIFEST.json"
        || (name.starts_with("bin/") && name.split('/').count() == 2)
}
fn safe_component(path: &Path, selected_root: Option<&Path>) -> Result<(u64, String)> {
    let metadata = fs::symlink_metadata(path)
        .with_context(|| format!("release component unavailable: {}", path.display()))?;
    ensure!(
        metadata.file_type().is_file(),
        "release component must be a regular file, not symlink"
    );
    if let Some(root) = selected_root {
        ensure!(
            path.canonicalize()?.starts_with(root.canonicalize()?),
            "release component escapes its selected directory"
        );
    }
    let size = metadata.len();
    ensure!(
        (1..=MAX_BINARY).contains(&size),
        "release component has invalid size"
    );
    let mut file = File::open(path)?;
    let (sha, counted) = hash_stream(&mut file, MAX_BINARY)?;
    ensure!(
        counted == size,
        "release file changed while being inventoried"
    );
    Ok((size, sha))
}
fn required_field<'a>(value: &'a Value, name: &str) -> Result<&'a str> {
    value
        .get(name)
        .and_then(Value::as_str)
        .with_context(|| format!("missing {name}"))
}
fn json_u64(value: &Value, name: &str) -> Result<u64> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing or invalid {name}"))
}
fn checked_revision(root: &Path) -> Result<String> {
    let check = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()?;
    ensure!(
        check.status.success() && check.stdout.is_empty(),
        "cannot package from dirty tracked checkout"
    );
    let rev = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", "HEAD"])
        .output()?;
    ensure!(rev.status.success(), "cannot determine Git revision");
    let id = std::str::from_utf8(&rev.stdout)?.trim();
    ensure!(revision_ok(id), "invalid source revision");
    Ok(id.to_owned())
}

#[derive(Clone)]
enum Input {
    Disk(PathBuf),
    Text(Vec<u8>),
}
#[derive(Clone)]
struct Item {
    input: Input,
    size: u64,
    sha: String,
}
impl Item {
    fn disk(path: PathBuf, root: Option<&Path>) -> Result<Self> {
        let (size, sha) = safe_component(&path, root)?;
        Ok(Self {
            input: Input::Disk(path),
            size,
            sha,
        })
    }
    fn text(bytes: Vec<u8>) -> Self {
        Self {
            size: bytes.len() as u64,
            sha: hash(&bytes),
            input: Input::Text(bytes),
        }
    }
    fn stream_into<W: Write>(&self, writer: &mut W) -> Result<()> {
        let mut reader: Box<dyn Read> = match &self.input {
            Input::Disk(path) => Box::new(File::open(path)?),
            Input::Text(bytes) => Box::new(bytes.as_slice()),
        };
        let mut context = HashContext::new(&SHA256);
        let mut amount = 0u64;
        let mut buffer = [0u8; 65_536];
        loop {
            let n = reader.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            amount = amount.checked_add(n as u64).context("size overflow")?;
            ensure!(
                amount <= self.size,
                "release input grew during archive creation"
            );
            context.update(&buffer[..n]);
            writer.write_all(&buffer[..n])?;
        }
        ensure!(
            amount == self.size && hex(context.finish().as_ref()) == self.sha,
            "component changed while being archived"
        );
        Ok(())
    }
}
#[derive(Clone)]
pub struct BuildRequest {
    pub root: PathBuf,
    pub host: PathBuf,
    pub native_dir: PathBuf,
    pub output_dir: PathBuf,
    pub platform: String,
    pub variant: String,
    pub runtime_dirs: Vec<PathBuf>,
    pub runtime_libs: Vec<String>,
}
struct Bundle {
    items: BTreeMap<String, Item>,
    manifest: Value,
}
fn add(items: &mut BTreeMap<String, Item>, name: String, item: Item) -> Result<()> {
    ensure!(valid_name(&name), "unsafe release archive member");
    ensure!(
        !items.keys().any(|other| other.eq_ignore_ascii_case(&name)),
        "conflicting case-insensitive release filenames"
    );
    ensure!(items.len() < MAX_MEMBERS, "too many release files");
    ensure!(items.insert(name, item).is_none(), "duplicate release file");
    Ok(())
}
fn collect(request: &BuildRequest, revision: &str, version: &str) -> Result<Bundle> {
    let suffix = platform_suffix(&request.platform)?;
    validate_variant(&request.variant)?;
    ensure!(revision_ok(revision), "invalid full Git source revision");
    ensure!(
        version_pattern().is_match(version),
        "invalid release version"
    );
    ensure!(
        request.host.file_name().and_then(|n| n.to_str()) == Some(&format!("twarok{suffix}")),
        "incorrect host executable filename"
    );
    let mut items = BTreeMap::new();
    add(
        &mut items,
        format!("bin/twarok{suffix}"),
        Item::disk(request.host.clone(), None)?,
    )?;
    let server = request.native_dir.join(format!("llama-server{suffix}"));
    add(
        &mut items,
        format!("bin/llama-server{suffix}"),
        Item::disk(server, Some(&request.native_dir))?,
    )?;
    let mut native = fs::read_dir(&request.native_dir)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    native.sort_by_key(|p| {
        p.file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
    });
    for path in native {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .context("non-UTF8 native filename")?;
        if library_pattern().is_match(name) {
            add(
                &mut items,
                format!("bin/{name}"),
                Item::disk(path.clone(), Some(&request.native_dir))?,
            )?;
        }
    }
    for directory in &request.runtime_dirs {
        ensure!(directory.is_dir(), "missing requested runtime directory");
    }
    let mut requested = BTreeSet::new();
    let mut runtime = BTreeMap::new();
    for name in &request.runtime_libs {
        ensure!(
            runtime_pattern().is_match(name),
            "unapproved vendor runtime library"
        );
        ensure!(
            request.platform == "windows-x86_64" || !windows_app_local_runtime(name),
            "MSVC app-local runtime is permitted only in Windows x86-64 bundles"
        );
        ensure!(
            requested.insert(name.to_ascii_lowercase()),
            "duplicate requested runtime library"
        );
        let mut matches = Vec::new();
        for dir in &request.runtime_dirs {
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let found = entry.file_name();
                if found.to_string_lossy().eq_ignore_ascii_case(name) && entry.path().is_file() {
                    matches.push(entry.path());
                }
            }
        }
        ensure!(
            matches.len() == 1,
            "runtime library must occur in exactly one directory"
        );
        let found = &matches[0];
        let original_name = found
            .file_name()
            .and_then(|s| s.to_str())
            .context("runtime library filename not UTF8")?
            .to_owned();
        let item = Item::disk(found.clone(), found.parent())?;
        add(&mut items, format!("bin/{original_name}"), item.clone())?;
        runtime.insert(original_name, item);
    }
    let mut runtime_names = runtime.keys().cloned().collect::<Vec<_>>();
    runtime_names.sort();
    let notes = format!(
        "Twarok {version} ({}, {} engine)\n\
LOCAL inference server / transport release candidate.\n\
Source revision: {revision}\n\
No models, keys, accounts or GPU drivers are included.\n\
twarok and llama-server are separate executables.\n\
Starting llama-server with a model explicitly loads that model.\n\
Do not expose inference endpoints outside your trusted environment.\n\
Vendor runtime libraries included: {}\n\
File hashes are checked; runtime dependencies, model answers, and GPU parity\n\
require separate acceptance on the target operating system.\n",
        request.platform,
        request.variant,
        if runtime_names.is_empty() {
            "none".to_owned()
        } else {
            runtime_names.join(", ")
        }
    );
    add(
        &mut items,
        "README.txt".into(),
        Item::text(notes.into_bytes()),
    )?;
    let listed = items
        .iter()
        .map(|(name, item)| json!({"path":name, "bytes":item.size, "sha256":item.sha}))
        .collect::<Vec<_>>();
    let libraries = runtime
        .iter()
        .map(|(name, item)| json!({"name":name, "bytes":item.size, "sha256":item.sha}))
        .collect::<Vec<_>>();
    let manifest = json!({
        "schema":"twarok.release_bundle.v1",
        "version":version,
        "platform":request.platform,
        "variant":request.variant,
        "source_revision":revision,
        "scope":if runtime.is_empty() {
            "cpu-binaries-and-native-libraries-only"
        } else {
            "native-binaries-and-libraries-plus-requested-vendor-runtime-only"
        },
        "binary_build_provenance":"not_attested_by_packager",
        "runtime_libraries":libraries,
        "files":listed,
    });
    let mut contents = serde_json::to_vec_pretty(&manifest)?;
    contents.push(b'\n');
    add(&mut items, "MANIFEST.json".into(), Item::text(contents))?;
    let total = items
        .values()
        .try_fold(0u64, |sum, item| sum.checked_add(item.size))
        .context("release total size overflow")?;
    ensure!(
        total <= MAX_UNCOMPRESSED,
        "release archive exceeds size limit"
    );
    Ok(Bundle { items, manifest })
}

fn write_items(bundle: &Bundle, output: &Path) -> Result<String> {
    ensure!(!output.exists(), "release ZIP exists; refusing replacement");
    fs::create_dir_all(output.parent().context("output archive has no directory")?)?;
    let filename = output
        .file_name()
        .and_then(|s| s.to_str())
        .context("archive filename invalid")?;
    let stage = output.with_file_name(format!(".{filename}.staged"));
    ensure!(
        !stage.exists(),
        "release staging ZIP exists; inspect before retry"
    );
    let attempt = (|| -> Result<String> {
        let staged = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stage)?;
        let mut zip = ZipWriter::new(staged);
        let time = DateTime::from_date_and_time(1980, 1, 1, 0, 0, 0)
            .map_err(|_| anyhow::anyhow!("invalid fixed ZIP epoch"))?;
        for (name, item) in &bundle.items {
            let mode = if name.starts_with("bin/") {
                0o755
            } else {
                0o644
            };
            let options = SimpleFileOptions::default()
                .compression_method(CompressionMethod::Deflated)
                .compression_level(Some(6))
                .last_modified_time(time)
                .unix_permissions(mode);
            zip.start_file(name, options)?;
            item.stream_into(&mut zip)?;
        }
        let done = zip.finish()?;
        done.sync_all()?;
        let inspected = verify(&stage)?;
        ensure!(
            inspected == bundle.manifest,
            "built archive manifest verification differs"
        );
        let mut archive = File::open(&stage)?;
        let (sha, _bytes) = hash_stream(&mut archive, MAX_UNCOMPRESSED)?;
        // Same-directory hard link provides create-new publication semantics on
        // supported local filesystems. This never overwrites another archive.
        fs::hard_link(&stage, output).context("cannot publish archive without overwriting")?;
        Ok(sha)
    })();
    let _ = fs::remove_file(&stage);
    attempt
}
pub fn build(req: &BuildRequest) -> Result<Value> {
    let revision = checked_revision(&req.root)?;
    let version = env!("CARGO_PKG_VERSION");
    let bundle = collect(req, &revision, version)?;
    let suffix = if req.variant == "cpu" {
        String::new()
    } else {
        format!("-{}", req.variant)
    };
    let output = req
        .output_dir
        .join(format!("twarok-{version}-{}{suffix}.zip", req.platform));
    let sha = write_items(&bundle, &output)?;
    Ok(json!({
        "status":"PASS",
        "archive":output.to_string_lossy().to_string(),
        "sha256":sha,
        "files":bundle.items.len()-1,
        "source_revision":revision,
    }))
}

pub fn verify(archive: &Path) -> Result<Value> {
    let metadata = fs::symlink_metadata(archive)?;
    ensure!(
        metadata.file_type().is_file() && metadata.len() <= MAX_UNCOMPRESSED,
        "release ZIP must be a regular bounded file"
    );
    let mut z = ZipArchive::new(File::open(archive)?)?;
    verify_archive(&mut z)
}

/// Reuse the same strict verifier on the already-open ZIP before extracting.
/// Keeping the open handle prevents a path-substitution between these phases.
pub(crate) fn verify_archive<R: Read + Seek>(z: &mut ZipArchive<R>) -> Result<Value> {
    ensure!(
        (3..=MAX_MEMBERS).contains(&z.len()),
        "unsafe ZIP entry count"
    );
    let mut members = BTreeSet::new();
    let mut folded = BTreeSet::new();
    let mut total = 0u64;
    for i in 0..z.len() {
        let file = z.by_index(i)?;
        let name = file.name()?.into_owned();
        ensure!(valid_name(&name), "unsafe release ZIP member path");
        ensure!(members.insert(name.clone()), "duplicate release member");
        ensure!(
            folded.insert(name.to_ascii_lowercase()),
            "case-colliding release members"
        );
        ensure!(!file.is_dir(), "ZIP contains directory");
        if let Some(mode) = file.unix_mode() {
            let kind = mode & 0o170000;
            ensure!(
                kind == 0 || kind == 0o100000,
                "ZIP contains symlink/special file"
            );
        }
        ensure!(
            matches!(
                file.compression(),
                CompressionMethod::Stored | CompressionMethod::Deflated
            ),
            "ZIP compression method unsupported for release"
        );
        ensure!(
            file.size() <= MAX_BINARY,
            "ZIP member exceeds safe size limit"
        );
        total = total
            .checked_add(file.size())
            .context("ZIP total overflow")?;
        ensure!(total <= MAX_UNCOMPRESSED, "ZIP unpacked size exceeds limit");
    }
    ensure!(
        members.contains("MANIFEST.json") && members.contains("README.txt"),
        "release metadata missing"
    );
    let manifest: Value = {
        let mut file = z.by_name("MANIFEST.json")?;
        ensure!(file.size() <= MAX_MANIFEST, "release manifest too large");
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        serde_json::from_slice(&buf).context("invalid release manifest JSON")?
    };
    ensure!(
        required_field(&manifest, "schema")? == "twarok.release_bundle.v1",
        "unknown release manifest schema"
    );
    let platform = required_field(&manifest, "platform")?;
    let suffix = platform_suffix(platform)?;
    let revision = required_field(&manifest, "source_revision")?;
    ensure!(revision_ok(revision), "invalid release revision");
    let variant = manifest
        .get("variant")
        .and_then(Value::as_str)
        .unwrap_or("cpu");
    validate_variant(variant)?;
    let required = [
        format!("bin/twarok{suffix}"),
        format!("bin/llama-server{suffix}"),
        "README.txt".into(),
    ]
    .into_iter()
    .collect::<BTreeSet<String>>();
    let runtime_rows = manifest
        .get("runtime_libraries")
        .and_then(Value::as_array)
        .context("invalid runtime manifest list")?;
    let mut runtimes = BTreeMap::<String, (u64, String)>::new();
    for row in runtime_rows {
        let name = required_field(row, "name")?;
        ensure!(
            runtime_pattern().is_match(name),
            "unapproved runtime library in manifest"
        );
        ensure!(
            platform == "windows-x86_64" || !windows_app_local_runtime(name),
            "MSVC app-local runtime is permitted only in Windows x86-64 bundles"
        );
        ensure!(
            !runtimes.keys().any(|key| key.eq_ignore_ascii_case(name)),
            "duplicate runtime manifest library"
        );
        let length = json_u64(row, "bytes")?;
        let sha = required_field(row, "sha256")?;
        ensure!(
            (1..=MAX_BINARY).contains(&length)
                && sha.len() == 64
                && sha
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "invalid runtime manifest checksum or length"
        );
        runtimes.insert(name.to_owned(), (length, sha.to_owned()));
    }
    let listed = manifest
        .get("files")
        .and_then(Value::as_array)
        .context("invalid file manifest list")?;
    let mut expected = BTreeMap::<String, (u64, String)>::new();
    for row in listed {
        let name = required_field(row, "path")?;
        ensure!(
            valid_name(name) && name != "MANIFEST.json",
            "invalid release file path"
        );
        let size = json_u64(row, "bytes")?;
        let sha = required_field(row, "sha256")?;
        ensure!(
            size <= MAX_BINARY
                && sha.len() == 64
                && sha
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "invalid file checksum or size"
        );
        ensure!(
            expected
                .insert(name.to_owned(), (size, sha.to_owned()))
                .is_none(),
            "duplicate release inventory entry"
        );
    }
    ensure!(
        required.is_subset(&expected.keys().cloned().collect()),
        "missing required executables"
    );
    let mut names = members.clone();
    names.remove("MANIFEST.json");
    ensure!(
        expected.keys().cloned().collect::<BTreeSet<_>>() == names,
        "release ZIP file inventory differs from manifest"
    );
    for (name, (bytes, sha)) in &expected {
        if let Some(rest) = name.strip_prefix("bin/") {
            if !required.contains(name) && !library_pattern().is_match(rest) {
                ensure!(runtimes.contains_key(rest), "unapproved native component");
            }
            if runtime_pattern().is_match(rest) {
                ensure!(
                    runtimes.contains_key(rest),
                    "unlisted vendor runtime library"
                );
            }
        }
        let mut file = z.by_name(name)?;
        let (actual_sha, actual_bytes) = hash_stream(&mut file, MAX_BINARY)?;
        ensure!(
            actual_bytes == *bytes && actual_sha == *sha,
            "release file digest/length mismatch"
        );
    }
    for (name, expected_hash) in runtimes {
        let member = format!("bin/{name}");
        let row = expected
            .get(&member)
            .context("manifest runtime library absent from release")?;
        ensure!(
            row == &expected_hash,
            "runtime SHA256/size differs from release inventory"
        );
    }
    Ok(manifest)
}

pub fn verify_summary(path: &Path) -> Result<Value> {
    let info = verify(path)?;
    Ok(json!({
        "status":"PASS",
        "platform":required_field(&info,"platform")?,
        "variant":info.get("variant").and_then(Value::as_str).unwrap_or("cpu"),
        "files":info["files"].as_array().context("missing release file inventory")?.len(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(label: &str) -> (PathBuf, BuildRequest) {
        let root =
            std::env::temp_dir().join(format!("twarok-release-{label}-{}", std::process::id()));
        assert!(!root.exists(), "refusing to replace old test fixture");
        fs::create_dir_all(root.join("native")).unwrap();
        fs::create_dir_all(root.join("out")).unwrap();
        fs::create_dir_all(root.join("runtime")).unwrap();
        fs::write(root.join("twarok.exe"), b"MZ").unwrap();
        fs::write(root.join("native/llama-server.exe"), b"MZ-LLAMA-SERVER").unwrap();
        fs::write(root.join("native/ggml.dll"), b"MZ-GGML").unwrap();
        fs::write(root.join("native/llama-common.dll"), b"MZ-COMMON").unwrap();
        fs::write(root.join("native/libggml-cpu.dll"), b"MZ-CPU").unwrap();
        fs::write(root.join("native/secret.env"), b"NEVER_PACKAGE").unwrap();
        fs::write(root.join("native/private.gguf"), b"NEVER_PACKAGE").unwrap();
        fs::write(root.join("runtime/sycl9.dll"), b"MZ-SYCL9").unwrap();
        fs::write(root.join("runtime/dnnl.dll"), b"MZ-DNNL").unwrap();
        fs::write(root.join("runtime/evil.dll"), b"NEVER_PACKAGE").unwrap();
        let request = BuildRequest {
            root: root.clone(),
            host: root.join("twarok.exe"),
            native_dir: root.join("native"),
            output_dir: root.join("out"),
            platform: "windows-x86_64".into(),
            variant: "cpu".into(),
            runtime_dirs: vec![root.join("runtime")],
            runtime_libs: Vec::new(),
        };
        (root, request)
    }
    #[test]
    fn dry_run_inventory_matches_python_allowlist() {
        let (root, request) = fixture("inventory");
        let bundle = collect(&request, &"a".repeat(40), "0.1.0").unwrap();
        let names = bundle.items.keys().map(String::as_str).collect::<Vec<_>>();
        assert_eq!(
            names,
            vec![
                "MANIFEST.json",
                "README.txt",
                "bin/ggml.dll",
                "bin/libggml-cpu.dll",
                "bin/llama-common.dll",
                "bin/llama-server.exe",
                "bin/twarok.exe"
            ]
        );
        assert!(bundle.manifest["files"].as_array().unwrap().len() == 6);
        assert_eq!(bundle.manifest["source_revision"], "a".repeat(40));
        assert!(!bundle
            .items
            .values()
            .any(|x| x.sha == hash(b"NEVER_PACKAGE")));
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn explicit_windows_app_local_msvc_runtime_is_exact_and_opt_in() {
        let (root, mut request) = fixture("msvc-local");
        let allowed = [
            "msvcp140.dll",
            "vcomp140.dll",
            "vcruntime140.dll",
            "vcruntime140_1.dll",
        ];
        for name in allowed {
            fs::write(root.join("runtime").join(name), b"MZ-TEST-FIXTURE").unwrap();
            assert!(runtime_pattern().is_match(name));
            assert!(windows_app_local_runtime(name));
        }
        let default = collect(&request, &"a".repeat(40), "0.1.0").unwrap();
        assert!(default.manifest["runtime_libraries"]
            .as_array()
            .unwrap()
            .is_empty());
        request.runtime_libs = allowed.iter().map(|v| (*v).to_owned()).collect();
        let with_local = collect(&request, &"a".repeat(40), "0.1.0").unwrap();
        assert_eq!(
            with_local.manifest["runtime_libraries"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        for name in allowed {
            assert!(with_local.items.contains_key(&format!("bin/{name}")));
        }
        assert!(!runtime_pattern().is_match("msvcp140_custom.dll"));
        assert!(!runtime_pattern().is_match("vcruntime140_2.dll"));
        request.runtime_libs.push("msvcp140_custom.dll".into());
        assert!(collect(&request, &"a".repeat(40), "0.1.0").is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn reproducible_archive_and_self_verification() {
        let (root, request) = fixture("repro");
        let bundle = collect(&request, &"a".repeat(40), "0.1.0").unwrap();
        let first = root.join("out/one.zip");
        let second = root.join("out/two.zip");
        let a = write_items(&bundle, &first).unwrap();
        let b = write_items(&bundle, &second).unwrap();
        assert_eq!(a, b);
        assert_eq!(fs::read(&first).unwrap(), fs::read(&second).unwrap());
        assert_eq!(verify(&first).unwrap(), bundle.manifest);
        assert!(write_items(&bundle, &first).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn runtime_allowlist_and_variant_proved() {
        let (root, mut request) = fixture("runtime");
        request.variant = "sycl".to_owned();
        request.runtime_libs = vec!["sycl9.dll".into(), "dnnl.dll".into()];
        let bundle = collect(&request, &"a".repeat(40), "0.1.0").unwrap();
        assert_eq!(bundle.manifest["variant"], "sycl");
        assert_eq!(
            bundle.manifest["runtime_libraries"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(bundle.manifest["runtime_libraries"][0]["name"], "dnnl.dll");
        assert!(bundle.items.contains_key("bin/sycl9.dll"));
        assert!(bundle.items.contains_key("bin/dnnl.dll"));
        let archive = root.join("out/runtime.zip");
        write_items(&bundle, &archive).unwrap();
        assert_eq!(verify_summary(&archive).unwrap()["variant"], "sycl");
        request.runtime_libs.push("evil.dll".into());
        assert!(collect(&request, &"a".repeat(40), "0.1.0").is_err());
        request.runtime_libs = vec!["sycl9.dll".into(), "SYCL9.DLL".into()];
        assert!(collect(&request, &"a".repeat(40), "0.1.0").is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn tampered_payload_and_extra_member_rejected() {
        let (root, request) = fixture("tamper");
        let bundle = collect(&request, &"a".repeat(40), "0.1.0").unwrap();
        let archive = root.join("out/baseline.zip");
        write_items(&bundle, &archive).unwrap();
        let wrong = root.join("out/tamper.zip");
        let out = File::create(&wrong).unwrap();
        let mut writer = ZipWriter::new(out);
        let mut input = ZipArchive::new(File::open(&archive).unwrap()).unwrap();
        for i in 0..input.len() {
            let mut entry = input.by_index(i).unwrap();
            let name = entry.name().unwrap().into_owned();
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            if name == "bin/twarok.exe" {
                bytes.extend_from_slice(b"changed");
            }
            writer
                .start_file(
                    name,
                    SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
                )
                .unwrap();
            writer.write_all(&bytes).unwrap();
        }
        writer.finish().unwrap();
        assert!(verify(&wrong).is_err());
        let extra = root.join("out/extra.zip");
        let mut writer = ZipWriter::new(File::create(&extra).unwrap());
        writer
            .start_file("../escape", SimpleFileOptions::default())
            .unwrap();
        writer.write_all(b"unsafe").unwrap();
        writer.finish().unwrap();
        assert!(verify(&extra).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn invalid_platform_version_component_and_case_conflicts_rejected() {
        let (root, mut request) = fixture("reject");
        request.platform = "unknown".into();
        assert!(collect(&request, &"a".repeat(40), "0.1.0").is_err());
        request.platform = "windows-x86_64".into();
        assert!(collect(&request, "abc", "0.1.0").is_err());
        assert!(collect(&request, &"a".repeat(40), "release/invalid").is_err());
        let mut used = BTreeMap::new();
        add(
            &mut used,
            "bin/ggml.dll".into(),
            Item::text(b"ONE".to_vec()),
        )
        .unwrap();
        assert!(add(
            &mut used,
            "bin/GGML.DLL".into(),
            Item::text(b"TWO".to_vec())
        )
        .is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn reject_symlink_zip_entry_and_duplicate_case_names() {
        let (root, _request) = fixture("symlink");
        let path = root.join("out/bad.zip");
        {
            let mut writer = ZipWriter::new(File::create(&path).unwrap());
            writer
                .start_file("MANIFEST.json", SimpleFileOptions::default())
                .unwrap();
            writer.write_all(b"{}").unwrap();
            writer
                .start_file("README.txt", SimpleFileOptions::default())
                .unwrap();
            writer.write_all(b"readme").unwrap();
            writer
                .add_symlink(
                    "bin/twarok.exe",
                    "../../escape",
                    SimpleFileOptions::default(),
                )
                .unwrap();
            writer.finish().unwrap();
        }
        assert!(verify(&path).is_err());
        let path2 = root.join("out/case.zip");
        {
            let mut writer = ZipWriter::new(File::create(&path2).unwrap());
            for name in [
                "MANIFEST.json",
                "README.txt",
                "bin/ggml.dll",
                "bin/GGML.dll",
            ] {
                writer
                    .start_file(name, SimpleFileOptions::default())
                    .unwrap();
                writer.write_all(b"dummy").unwrap();
            }
            writer.finish().unwrap();
        }
        assert!(verify(&path2).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn linux_release_and_native_allowlist() {
        let (root, mut request) = fixture("linux");
        let native = root.join("native-linux");
        fs::create_dir(&native).unwrap();
        fs::write(root.join("twarok"), b"\x7fELF-HOST").unwrap();
        fs::write(native.join("llama-server"), b"\x7fELF-SERVER").unwrap();
        fs::write(native.join("libggml-cpu.so.0"), b"\x7fELF-GGML").unwrap();
        fs::write(native.join("private.gguf"), b"NEVER_PACKAGE").unwrap();
        request.platform = "linux-x86_64".into();
        request.host = root.join("twarok");
        request.native_dir = native;
        let bundle = collect(&request, &"a".repeat(40), "0.1.0").unwrap();
        assert_eq!(bundle.manifest["platform"], "linux-x86_64");
        assert!(bundle.items.contains_key("bin/twarok"));
        assert!(bundle.items.contains_key("bin/llama-server"));
        assert!(bundle.items.contains_key("bin/libggml-cpu.so.0"));
        assert!(!bundle.items.contains_key("bin/private.gguf"));
        let out = root.join("out/linux.zip");
        write_items(&bundle, &out).unwrap();
        assert_eq!(verify_summary(&out).unwrap()["platform"], "linux-x86_64");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn legacy_python_manifest_bytes_for_simple_fixture() {
        let (root, request) = fixture("manifest");
        let bundle = collect(&request, &"a".repeat(40), "0.1.0").unwrap();
        let text = match &bundle.items["MANIFEST.json"].input {
            Input::Text(bytes) => std::str::from_utf8(bytes).unwrap().to_owned(),
            _ => unreachable!(),
        };
        assert!(text.ends_with('\n'));
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            bundle.manifest
        );
        let readme = match &bundle.items["README.txt"].input {
            Input::Text(bytes) => std::str::from_utf8(bytes).unwrap(),
            _ => unreachable!(),
        };
        assert!(readme.contains("Vendor runtime libraries included: none"));
        assert!(readme.contains("LOCAL inference server / transport release candidate."));
        fs::remove_dir_all(root).unwrap();
    }
}
