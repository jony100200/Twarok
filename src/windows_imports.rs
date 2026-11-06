//! Read-only Windows PE import inventory for a verified release ZIP.
//! No executable is loaded; imported DLL names are not proof of deployment.
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{collections::BTreeSet, fs::File, io::Read, path::Path};
use zip::ZipArchive;

fn u16_at(bytes: &[u8], at: usize) -> Result<u16> {
    let part = bytes
        .get(at..at.checked_add(2).context("PE offset overflow")?)
        .context("truncated PE u16")?;
    Ok(u16::from_le_bytes(part.try_into()?))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32> {
    let part = bytes
        .get(at..at.checked_add(4).context("PE offset overflow")?)
        .context("truncated PE u32")?;
    Ok(u32::from_le_bytes(part.try_into()?))
}

#[derive(Clone, Copy)]
struct Section {
    rva: u32,
    virtual_size: u32,
    raw_offset: u32,
    raw_size: u32,
}

fn file_offset(bytes: &[u8], sections: &[Section], rva: u32) -> Result<usize> {
    for section in sections {
        let span = section.virtual_size.max(section.raw_size);
        if let Some(delta) = rva.checked_sub(section.rva) {
            if delta < span && delta < section.raw_size {
                let at = usize::try_from(
                    section
                        .raw_offset
                        .checked_add(delta)
                        .context("PE section offset overflow")?,
                )?;
                ensure!(at < bytes.len(), "PE RVA points beyond file");
                return Ok(at);
            }
        }
    }
    bail!("PE import RVA is not in a file-backed section")
}

fn imported_dlls(bytes: &[u8]) -> Result<BTreeSet<String>> {
    ensure!(bytes.get(..2) == Some(b"MZ".as_slice()), "not a PE image");
    let nt = usize::try_from(u32_at(bytes, 0x3c)?)?;
    ensure!(
        bytes.get(nt..nt.checked_add(4).context("NT header overflow")?)
            == Some(b"PE\0\0".as_slice()),
        "invalid PE signature"
    );
    let coff = nt.checked_add(4).context("PE header overflow")?;
    ensure!(u16_at(bytes, coff)? == 0x8664, "PE image is not x86-64");
    let count = usize::from(u16_at(bytes, coff + 2)?);
    ensure!((1..=96).contains(&count), "invalid PE section count");
    let opt_size = usize::from(u16_at(bytes, coff + 16)?);
    let opt = coff + 20;
    ensure!(
        u16_at(bytes, opt)? == 0x20b,
        "Windows x86-64 PE must use PE32+"
    );
    let directory = 112; // PE32+ data directories
    ensure!(
        opt_size >= directory + 16,
        "PE optional header lacks import directory"
    );
    let dir = opt + directory + 8; // IMAGE_DIRECTORY_ENTRY_IMPORT
    let import_rva = u32_at(bytes, dir)?;
    let import_size = u32_at(bytes, dir + 4)?;
    let sections_offset = opt
        .checked_add(opt_size)
        .context("section offset overflow")?;
    let mut sections = Vec::with_capacity(count);
    for i in 0..count {
        let pos = sections_offset
            .checked_add(i * 40)
            .context("section overflow")?;
        sections.push(Section {
            virtual_size: u32_at(bytes, pos + 8)?,
            rva: u32_at(bytes, pos + 12)?,
            raw_size: u32_at(bytes, pos + 16)?,
            raw_offset: u32_at(bytes, pos + 20)?,
        });
    }
    if import_rva == 0 && import_size == 0 {
        return Ok(BTreeSet::new());
    }
    ensure!(
        import_rva != 0 && import_size >= 20 && import_size <= 65_536,
        "invalid PE import directory"
    );
    let start = file_offset(bytes, &sections, import_rva)?;
    let mut dlls = BTreeSet::new();
    let mut terminated = false;
    for i in 0..(usize::try_from(import_size)? / 20).min(256) {
        let pos = start.checked_add(i * 20).context("descriptor overflow")?;
        let descriptor = bytes
            .get(pos..pos + 20)
            .context("truncated PE import descriptor")?;
        if descriptor.iter().all(|b| *b == 0) {
            terminated = true;
            break;
        }
        let name = file_offset(bytes, &sections, u32_at(bytes, pos + 12)?)?;
        let tail = bytes.get(name..).context("PE import name missing")?;
        let nul = tail
            .iter()
            .take(128)
            .position(|&b| b == 0)
            .context("PE imported DLL name is too long")?;
        let raw = &tail[..nul];
        ensure!(
            !raw.is_empty()
                && raw
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')),
            "invalid PE imported DLL name"
        );
        let name = std::str::from_utf8(raw)?.to_ascii_lowercase();
        ensure!(name.ends_with(".dll"), "PE import does not name a DLL");
        dlls.insert(name);
    }
    ensure!(terminated, "PE import descriptors lack terminator");
    Ok(dlls)
}

fn runtime_dependency(name: &str) -> bool {
    [
        "vcruntime",
        "msvcp",
        "vcomp",
        "concrt",
        "msvcr",
        "libiomp",
        "ucrtbase",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}

/// Inventory direct PE imports from each executable/native DLL in an already
/// hash-verified Windows release archive. Never performs LoadLibrary or starts a process.
pub fn audit_release(archive: &Path) -> Result<Value> {
    let mut zip = ZipArchive::new(File::open(archive)?)?;
    let manifest = crate::release_bundle::verify_archive(&mut zip)?;
    ensure!(
        manifest["platform"] == "windows-x86_64",
        "PE import inventory requires a Windows x86-64 release archive"
    );
    let mut names = BTreeSet::new();
    for i in 0..zip.len() {
        let name = zip.by_index(i)?.name()?.into_owned();
        if name.starts_with("bin/") && (name.ends_with(".dll") || name.ends_with(".exe")) {
            names.insert(name);
        }
    }
    let packaged = names
        .iter()
        .filter_map(|p| p.strip_prefix("bin/"))
        .map(str::to_ascii_lowercase)
        .collect::<BTreeSet<_>>();
    let mut files = Vec::new();
    let mut external_runtimes = BTreeSet::new();
    let mut other_external = BTreeSet::new();
    for path in names {
        let mut input = zip.by_name(&path)?;
        ensure!(
            input.size() <= 128 * 1024 * 1024,
            "PE image exceeds 128 MiB static-inventory bound"
        );
        let mut bytes = Vec::with_capacity(usize::try_from(input.size())?);
        input.read_to_end(&mut bytes)?;
        let imports =
            imported_dlls(&bytes).with_context(|| format!("PE imports invalid: {path}"))?;
        for dll in &imports {
            if !packaged.contains(dll) {
                if runtime_dependency(dll) {
                    external_runtimes.insert(dll.clone());
                } else {
                    other_external.insert(dll.clone());
                }
            }
        }
        files.push(json!({"file":path, "imports":imports}));
    }
    Ok(json!({
        "schema":"twarok.windows_pe_imports.v1",
        "source_revision":manifest["source_revision"],
        "files":files,
        "bundled_dlls":packaged.into_iter().filter(|s| s.ends_with(".dll")).collect::<Vec<_>>(),
        "external_runtime_imports":external_runtimes,
        "other_external_imports":other_external,
        "verdict":"INVENTORY_ONLY",
        "note":"Static direct PE imports only; not delay-load imports or transitive system DLL closure. Presence, version, architecture and clean-machine compatibility of external DLLs are NOT verified."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(import: &str) -> Vec<u8> {
        let mut bytes = vec![0u8; 0x600];
        bytes[0..2].copy_from_slice(b"MZ");
        bytes[0x3c..0x40].copy_from_slice(&(0x80u32).to_le_bytes());
        bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
        bytes[0x84..0x86].copy_from_slice(&(0x8664u16).to_le_bytes());
        bytes[0x86..0x88].copy_from_slice(&(1u16).to_le_bytes());
        bytes[0x94..0x96].copy_from_slice(&(0xf0u16).to_le_bytes());
        bytes[0x98..0x9a].copy_from_slice(&(0x20bu16).to_le_bytes());
        // Import table starts at RVA 0x1010, two descriptor entries.
        bytes[0x110..0x114].copy_from_slice(&(0x1010u32).to_le_bytes());
        bytes[0x114..0x118].copy_from_slice(&(40u32).to_le_bytes());
        // One .rdata section, RVA 0x1000, disk offset 0x200.
        bytes[0x190..0x194].copy_from_slice(&(0x300u32).to_le_bytes());
        bytes[0x194..0x198].copy_from_slice(&(0x1000u32).to_le_bytes());
        bytes[0x198..0x19c].copy_from_slice(&(0x300u32).to_le_bytes());
        bytes[0x19c..0x1a0].copy_from_slice(&(0x200u32).to_le_bytes());
        bytes[0x21c..0x220].copy_from_slice(&(0x1050u32).to_le_bytes());
        let start = 0x250;
        bytes[start..start + import.len()].copy_from_slice(import.as_bytes());
        bytes
    }

    #[test]
    fn imports_a_runtime_dll_without_loading() {
        let imports = imported_dlls(&sample("VCOMP140.dll")).unwrap();
        assert!(imports.contains("vcomp140.dll"));
        assert_eq!(imports.len(), 1);
        assert!(runtime_dependency("vcomp140.dll"));
    }

    #[test]
    fn malformed_import_rva_fails_closed() {
        let mut bytes = sample("KERNEL32.dll");
        bytes[0x21c..0x220].copy_from_slice(&(0x9000u32).to_le_bytes());
        assert!(imported_dlls(&bytes).is_err());
        assert!(imported_dlls(b"not-pe").is_err());
        let mut wrong_arch = sample("KERNEL32.dll");
        wrong_arch[0x84..0x86].copy_from_slice(&(0x14cu16).to_le_bytes());
        assert!(imported_dlls(&wrong_arch).is_err());
    }
}
