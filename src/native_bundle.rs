//! Read-only, fail-closed validation of a pinned native-source transfer bundle.
//! The imported Git SHA-1 and SHA-256/privacy contracts come from native_integrity;
//! this module owns only gzip/tar transfer validation. It never writes engine/native.
use crate::native_integrity::{
    git_blob_sha, native_privacy_check, read_lock, sha256_hex, str_field, usize_field,
    valid_rel_name, SourceLock, MAX_FILES, MAX_FILE_BYTES, MAX_SOURCE_BYTES,
};
use anyhow::{ensure, Context, Result};
use flate2::read::GzDecoder;
use ring::digest::{digest, Context as ShaContext, SHA256};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
};
use tar::Archive;

const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_ARCHIVE_BYTES: u64 = 192 * 1024 * 1024;
const MAX_DECOMPRESSED_TAR_BYTES: u64 = 180 * 1024 * 1024;

#[derive(Clone)]
struct Expected {
    sha: String,
    size: u64,
    mode: String,
}

struct Scanned {
    bytes: u64,
    count: usize,
    digest: String,
}

/// Verify the bundle manifest, then scan each archive entry without extracting.
/// This is deliberately not an apply/replace operation.
pub fn verify(root: &Path, folder: &Path) -> Result<Value> {
    verify_into(root, folder, None)
}

/// Stage the bytes only inside a newly created, caller-owned empty directory.
/// Every entry is revalidated before it is written; no destination tree is touched.
pub(crate) fn stage_verified(root: &Path, folder: &Path, stage: &Path) -> Result<Value> {
    ensure!(
        stage.is_dir() && fs::read_dir(stage)?.next().is_none(),
        "stage must be an empty directory"
    );
    verify_into(root, folder, Some(stage))
}

fn verify_into(root: &Path, folder: &Path, stage: Option<&Path>) -> Result<Value> {
    let lock = read_lock(&root.join("engine/source-lock.json"))?;
    let manifest_file = folder.join("source-bundle-manifest.json");
    let archive_file = folder.join("native-source.tar.gz");
    let manifest_metadata =
        fs::symlink_metadata(&manifest_file).context("source bundle manifest missing")?;
    ensure!(
        manifest_metadata.file_type().is_file() && manifest_metadata.len() <= MAX_MANIFEST_BYTES,
        "manifest must be a regular bounded file"
    );
    let manifest: Value = serde_json::from_slice(&fs::read(manifest_file)?)
        .context("native bundle manifest is not JSON")?;
    let expected = validate_manifest(&lock, &manifest)?;
    let metadata = fs::symlink_metadata(&archive_file).context("source bundle archive missing")?;
    ensure!(
        metadata.file_type().is_file() && metadata.len() <= MAX_ARCHIVE_BYTES,
        "native archive is not a bounded regular file"
    );
    let gz = GzDecoder::new(File::open(&archive_file)?);
    let scanned = scan_archive_into(gz.take(MAX_DECOMPRESSED_TAR_BYTES), &expected, stage)?;
    ensure!(
        scanned.bytes == usize_field(&manifest, "bundle_file_bytes")? as u64,
        "native bundle byte count differs from manifest"
    );
    ensure!(
        scanned.digest == str_field(&manifest, "content_manifest_sha256")?,
        "native bundle aggregate SHA-256 differs from manifest"
    );
    let lock_json: Value = serde_json::from_slice(&lock.raw)?;
    let changed: Vec<_> = lock.overrides.keys().cloned().collect();
    Ok(json!({
        "schema":"twarok.native_source_snapshot.v2",
        "status":"validated_dry_run",
        "source_repository":str_field(&lock_json,"source_repository")?,
        "source_commit":lock.commit,
        "source_tree_sha":str_field(&lock_json,"source_tree_sha")?,
        "source_lock_sha256":sha256_hex(&lock.raw),
        "imported_file_count":scanned.count,
        "original_source_blobs_verified":scanned.count,
        "imported_bytes":scanned.bytes,
        "ignored_archive_entries":0,
        "content_manifest_sha256":scanned.digest,
        "source_path_prefix":"engine/native",
        "preserved_privacy_overrides":changed,
        "preserved_functional_overrides":lock.functional_overrides.keys().collect::<Vec<_>>(),
        "native_build":"NOT_RUN",
        "hardware_execution":"NOT_RUN"
    }))
}

fn validate_manifest(lock: &SourceLock, manifest: &Value) -> Result<BTreeMap<String, Expected>> {
    let lock_json: Value = serde_json::from_slice(&lock.raw)?;
    ensure!(
        str_field(manifest, "schema")? == "twarok.native_transfer_bundle.v1",
        "unsupported native transfer bundle schema"
    );
    ensure!(
        str_field(manifest, "source_commit")? == lock.commit,
        "transfer bundle commit differs from pinned source"
    );
    ensure!(
        str_field(manifest, "source_tree")? == str_field(&lock_json, "source_tree_sha")?,
        "transfer bundle tree differs from pinned source"
    );
    ensure!(
        usize_field(manifest, "file_count")? == lock.files.len(),
        "transfer bundle file count disagrees with source lock"
    );
    ensure!(
        usize_field(manifest, "source_bytes")? as u64
            == lock.files.values().map(|file| file.len).sum::<u64>(),
        "transfer bundle original byte count disagrees with lock"
    );
    ensure!(
        manifest.get("privacy_redactions") == Some(&json!(lock.overrides)),
        "transfer bundle privacy override set differs from lock"
    );
    ensure!(
        manifest
            .get("functional_overrides")
            .cloned()
            .unwrap_or_else(|| json!({}))
            == json!(lock.functional_overrides),
        "transfer bundle functional override set differs from lock"
    );
    let records = manifest
        .get("files")
        .and_then(Value::as_array)
        .context("native bundle has no file records")?;
    ensure!(
        records.len() == lock.files.len() && records.len() <= MAX_FILES,
        "transfer bundle record count invalid"
    );
    let mut out = BTreeMap::new();
    for record in records {
        let row = record
            .as_array()
            .context("malformed transfer bundle file record")?;
        ensure!(row.len() == 5, "expected five transfer bundle file fields");
        let name = row[0].as_str().context("invalid transfer bundle path")?;
        ensure!(valid_rel_name(name), "unsafe transfer path");
        let pinned = lock
            .files
            .get(name)
            .context("bundle path is not in pinned source lock")?;
        ensure!(
            row[1].as_str() == Some(&pinned.blob) && row[4].as_str() == Some(&pinned.mode),
            "transfer bundle original blob/mode disagrees with lock"
        );
        let sha = lock.approved_blob(name);
        ensure!(
            row[2].as_str() == Some(sha.as_str()),
            "transfer bundle sanitized blob is neither original nor audited override"
        );
        let size = row[3]
            .as_u64()
            .context("invalid transfer bundle file length")?;
        ensure!(
            size <= MAX_FILE_BYTES,
            "transfer bundle file exceeds bounded size"
        );
        ensure!(
            out.insert(
                name.to_owned(),
                Expected {
                    sha: sha.to_owned(),
                    size,
                    mode: pinned.mode.clone()
                }
            )
            .is_none(),
            "duplicate transfer bundle entry"
        );
    }
    ensure!(
        out.len() == lock.files.len(),
        "transfer manifest is incomplete"
    );
    Ok(out)
}

#[cfg(test)]
fn scan_archive<R: Read>(reader: R, expected: &BTreeMap<String, Expected>) -> Result<Scanned> {
    scan_archive_into(reader, expected, None)
}

fn scan_archive_into<R: Read>(
    reader: R,
    expected: &BTreeMap<String, Expected>,
    stage: Option<&Path>,
) -> Result<Scanned> {
    let mut archive = Archive::new(reader);
    let mut found = BTreeMap::<String, [u8; 32]>::new();
    let mut bytes = 0u64;
    for item in archive
        .entries()
        .context("invalid native gzip/tar archive")?
    {
        let mut entry = item.context("invalid native tar entry")?;
        let relative = entry.path().context("invalid transfer tar path")?;
        let name = relative
            .to_str()
            .context("non-UTF8 transfer tar name")?
            .replace('\\', "/");
        ensure!(
            !entry.header().path_bytes().contains(&b'\\') && valid_rel_name(&name),
            "unsafe native tar path"
        );
        ensure!(
            entry.header().entry_type().is_file(),
            "native tar includes link or non-file"
        );
        let wanted = expected.get(&name).context("unlisted native tar path")?;
        ensure!(!found.contains_key(&name), "duplicate native tar path");
        ensure!(
            entry.size() == wanted.size && wanted.size <= MAX_FILE_BYTES,
            "source tar entry byte length differs from manifest"
        );
        let mode = if entry.header().mode().context("invalid native file mode")? & 0o100 != 0 {
            "100755"
        } else {
            "100644"
        };
        ensure!(
            mode == wanted.mode,
            "native source executable mode mismatch"
        );
        bytes = bytes
            .checked_add(wanted.size)
            .context("transfer bytes overflow")?;
        ensure!(
            bytes <= MAX_SOURCE_BYTES,
            "native bundle exceeds source-size budget"
        );
        let mut content = Vec::with_capacity(wanted.size as usize);
        entry
            .read_to_end(&mut content)
            .context("cannot read native tar bytes")?;
        ensure!(
            content.len() as u64 == wanted.size && git_blob_sha(&content) == wanted.sha,
            "native tar blob hash mismatch"
        );
        native_privacy_check(&name, &content)?;
        if let Some(stage) = stage {
            let dest = stage.join(&name);
            let parent = dest.parent().context("staged file lacks parent")?;
            fs::create_dir_all(parent).context("cannot create native staging subdirectory")?;
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&dest)
                .context("cannot create staged native file")?;
            output
                .write_all(&content)
                .context("cannot write staged native file")?;
            output
                .sync_all()
                .context("cannot sync staged native file")?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(
                    &dest,
                    fs::Permissions::from_mode(if wanted.mode == "100755" {
                        0o755
                    } else {
                        0o644
                    }),
                )?;
            }
        }
        let mut sha = [0u8; 32];
        sha.copy_from_slice(digest(&SHA256, &content).as_ref());
        found.insert(name, sha);
        ensure!(
            found.len() <= MAX_FILES,
            "native source count exceeds budget"
        );
    }
    ensure!(
        found.len() == expected.len() && found.keys().eq(expected.keys()),
        "native source archive is missing expected file(s)"
    );
    let mut digest = ShaContext::new(&SHA256);
    for (name, sha) in &found {
        digest.update(name.as_bytes());
        digest.update(&[0]);
        digest.update(sha);
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in digest.finish().as_ref() {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 15) as usize] as char);
    }
    Ok(Scanned {
        bytes,
        count: found.len(),
        digest: out,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::native_integrity::pinned_bytes;
    use flate2::{write::GzEncoder, Compression};
    use std::io::Cursor;
    use tar::{Builder, EntryType, Header};

    fn expected_file(path: &str, data: &[u8]) -> (String, Expected) {
        (
            path.to_owned(),
            Expected {
                sha: git_blob_sha(data),
                size: data.len() as u64,
                mode: "100644".to_owned(),
            },
        )
    }

    fn archive(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let gz = GzEncoder::new(Vec::new(), Compression::default());
        let mut builder = Builder::new(gz);
        for (name, contents, link) in entries {
            let mut header = Header::new_gnu();
            header.set_size(if *link { 0 } else { contents.len() as u64 });
            header.set_mode(0o644);
            if *link {
                header.set_entry_type(EntryType::Symlink);
                header.set_link_name("../escape").unwrap();
            } else {
                header.set_entry_type(EntryType::Regular);
            }
            header.set_cksum();
            builder
                .append_data(&mut header, name, if *link { &b""[..] } else { contents })
                .unwrap();
        }
        builder.finish().unwrap();
        builder.into_inner().unwrap().finish().unwrap()
    }

    #[test]
    fn valid_archive_digest_and_modes() {
        let a = b"int main() { return 0; }\n";
        let b = b"// native source\n";
        let expected: BTreeMap<_, _> = [
            expected_file("CMakeLists.txt", a),
            expected_file("src/hello.cpp", b),
        ]
        .into_iter()
        .collect();
        let blob = archive(&[("CMakeLists.txt", a, false), ("src/hello.cpp", b, false)]);
        let scan = scan_archive(GzDecoder::new(Cursor::new(blob)), &expected).unwrap();
        assert_eq!(scan.count, 2);
        assert_eq!(scan.bytes, (a.len() + b.len()) as u64);
        assert_eq!(scan.digest.len(), 64);
    }

    #[test]
    fn refuses_modified_blob_and_missing_entry() {
        let original = b"trusted\n";
        let expected: BTreeMap<_, _> = [expected_file("src/hello.cpp", original)]
            .into_iter()
            .collect();
        let tampered = archive(&[("src/hello.cpp", b"changed\n", false)]);
        assert!(scan_archive(GzDecoder::new(Cursor::new(tampered)), &expected).is_err());
        let empty = archive(&[]);
        assert!(scan_archive(GzDecoder::new(Cursor::new(empty)), &expected).is_err());
    }

    #[test]
    fn refuses_link_duplicate_and_unpinned_paths() {
        let original = b"source\n";
        let expected: BTreeMap<_, _> = [expected_file("src/hello.cpp", original)]
            .into_iter()
            .collect();
        let link = archive(&[("src/hello.cpp", b"", true)]);
        assert!(scan_archive(GzDecoder::new(Cursor::new(link)), &expected).is_err());
        let duplicated = archive(&[
            ("src/hello.cpp", original, false),
            ("src/hello.cpp", original, false),
        ]);
        assert!(scan_archive(GzDecoder::new(Cursor::new(duplicated)), &expected).is_err());
        let unpinned = archive(&[("src/unreviewed.cpp", original, false)]);
        assert!(scan_archive(GzDecoder::new(Cursor::new(unpinned)), &expected).is_err());
        assert!(!valid_rel_name("../secret.txt"));
        assert!(!valid_rel_name("src/../secret.txt"));
    }

    #[test]
    fn refuses_private_source_even_if_blob_is_pinned() {
        let secret = b"host 192.168.1.20\n";
        let expected: BTreeMap<_, _> = [expected_file("src/config.cpp", secret)]
            .into_iter()
            .collect();
        let blob = archive(&[("src/config.cpp", secret, false)]);
        assert!(scan_archive(GzDecoder::new(Cursor::new(blob)), &expected).is_err());
    }

    #[test]
    #[ignore = "large 3,517-file acceptance fixture; run explicitly, no model required"]
    fn full_pinned_native_transfer_roundtrip() {
        let chosen = std::env::var_os("TWAROK_TRANSFER_FIXTURE_DIR");
        let folder = chosen
            .as_ref()
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!("twarok-transfer-test-{}", std::process::id()))
            });
        let report = generate_full_fixture(&folder);
        assert_eq!(report["status"], "validated_dry_run");
        assert_eq!(report["imported_file_count"], 3021);
        if chosen.is_none() {
            fs::remove_dir_all(folder).unwrap();
        }
    }

    /// Shared full-size Rust fixture, used by R3A read-only and R3B apply tests.
    pub(crate) fn generate_full_fixture(folder: &Path) -> Value {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let lock = read_lock(&root.join("engine/source-lock.json")).unwrap();
        let lock_json: Value = serde_json::from_slice(&lock.raw).unwrap();
        assert!(
            !folder.exists(),
            "refusing to replace an existing bundle fixture"
        );
        fs::create_dir_all(folder).unwrap();
        let gz = GzEncoder::new(
            File::create(folder.join("native-source.tar.gz")).unwrap(),
            Compression::fast(),
        );
        let mut writer = Builder::new(gz);
        let mut accumulated = ShaContext::new(&SHA256);
        let mut records = Vec::with_capacity(lock.files.len());
        let mut sum = 0u64;
        for (name, original) in &lock.files {
            let path = root.join("engine/native").join(name);
            let source = fs::read(path).unwrap();
            let approved = lock.approved_blob(name);
            let canonical = pinned_bytes(name, &source, approved).unwrap();
            let data = canonical.as_ref();
            let mut header = Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(if original.mode == "100755" {
                0o755
            } else {
                0o644
            });
            header.set_entry_type(EntryType::Regular);
            header.set_cksum();
            writer
                .append_data(&mut header, name.as_str(), data)
                .unwrap();
            accumulated.update(name.as_bytes());
            accumulated.update(&[0]);
            accumulated.update(digest(&SHA256, data).as_ref());
            sum += data.len() as u64;
            records.push(json!([
                name,
                original.blob,
                approved,
                data.len(),
                original.mode
            ]));
        }
        writer.finish().unwrap();
        writer.into_inner().unwrap().finish().unwrap();
        let mut expected_digest = String::with_capacity(64);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for byte in accumulated.finish().as_ref() {
            expected_digest.push(HEX[(byte >> 4) as usize] as char);
            expected_digest.push(HEX[(byte & 15) as usize] as char);
        }
        let manifest = json!({
            "schema":"twarok.native_transfer_bundle.v1",
            "source_commit": lock.commit,
            "source_tree": str_field(&lock_json, "source_tree_sha").unwrap(),
            "file_count": lock.files.len(),
            "source_bytes": lock.files.values().map(|v| v.len).sum::<u64>(),
            "privacy_redactions":lock.overrides,
            "functional_overrides":lock.functional_overrides,
            "files":records,
            "bundle_file_bytes":sum,
            "content_manifest_sha256":expected_digest
        });
        fs::write(
            folder.join("source-bundle-manifest.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let report = verify(root, folder).unwrap();
        assert_eq!(report["imported_file_count"], 3021);
        assert_eq!(report["status"], "validated_dry_run");
        assert_eq!(report["content_manifest_sha256"], expected_digest);
        assert_eq!(report["imported_bytes"], sum);
        report
    }

    #[test]
    fn complete_manifest_rejects_identity_mode_and_path_tampering() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let lock = read_lock(&root.join("engine/source-lock.json")).unwrap();
        let lock_json: Value = serde_json::from_slice(&lock.raw).unwrap();
        let records: Vec<_> = lock
            .files
            .iter()
            .map(|(name, original)| {
                let sha = lock.approved_blob(name);
                json!([name, original.blob, sha, original.len, original.mode])
            })
            .collect();
        let valid = json!({
            "schema":"twarok.native_transfer_bundle.v1",
            "source_commit":lock.commit,
            "source_tree":str_field(&lock_json,"source_tree_sha").unwrap(),
            "file_count":lock.files.len(),
            "source_bytes":lock.files.values().map(|file|file.len).sum::<u64>(),
            "privacy_redactions":lock.overrides,
            "functional_overrides":lock.functional_overrides,
            "files":records,
        });
        assert_eq!(validate_manifest(&lock, &valid).unwrap().len(), 3021);
        let mut wrong_functional = valid.clone();
        wrong_functional["functional_overrides"] =
            json!({"ggml/src/ggml-sycl/ggml-sycl.cpp": "0000000000000000000000000000000000000000"});
        assert!(validate_manifest(&lock, &wrong_functional).is_err());
        let mut wrong_sha = valid.clone();
        wrong_sha["files"][0][2] = json!("0000000000000000000000000000000000000000");
        assert!(validate_manifest(&lock, &wrong_sha).is_err());
        let mut wrong_mode = valid.clone();
        wrong_mode["files"][0][4] = json!("100000");
        assert!(validate_manifest(&lock, &wrong_mode).is_err());
        let mut duplicate = valid.clone();
        let first = duplicate["files"][0].clone();
        duplicate["files"][1] = first;
        assert!(validate_manifest(&lock, &duplicate).is_err());
        let mut overridden = valid;
        overridden["privacy_redactions"] = json!({});
        assert!(validate_manifest(&lock, &overridden).is_err());
    }

    #[test]
    fn refuses_parent_directory_tar_header_before_extracting() {
        let content = b"untouched\n";
        let expected: BTreeMap<_, _> = [expected_file("src/hello.cpp", content)]
            .into_iter()
            .collect();
        let mut header = Header::new_gnu();
        header.set_path("src/hello.cpp").unwrap();
        header.set_size(content.len() as u64);
        header.set_mode(0o644);
        header.set_entry_type(EntryType::Regular);
        // Deliberately alter raw archive header after the tar builder's path validator.
        let unsafe_name = b"src/../secret.cpp";
        header.as_mut_bytes()[..100].fill(0);
        header.as_mut_bytes()[..unsafe_name.len()].copy_from_slice(unsafe_name);
        header.set_cksum();
        let mut builder = Builder::new(GzEncoder::new(Vec::new(), Compression::fast()));
        builder.append(&header, content.as_slice()).unwrap();
        builder.finish().unwrap();
        let compressed = builder.into_inner().unwrap().finish().unwrap();
        assert!(scan_archive(GzDecoder::new(Cursor::new(compressed)), &expected).is_err());
    }

    #[test]
    fn rejects_invalid_manifest_schema_before_io() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let lock = read_lock(&root.join("engine/source-lock.json")).unwrap();
        assert!(validate_manifest(&lock, &json!({"schema":"unsupported"})).is_err());
    }
}
