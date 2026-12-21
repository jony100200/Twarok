//! Read-only Windows WDDM GPU memory observation for the specific native child.
//! This does not manage a GPU, allocate resources or infer the chosen adapter.

use anyhow::{bail, ensure, Result};
use std::{ffi::c_void, ptr, thread, time::Duration};

const PDH_FMT_LARGE: u32 = 0x00000400;
const PDH_FMT_NOSCALE: u32 = 0x00001000;
const PDH_MORE_DATA: u32 = 0x800007D2;
const MAX_BUFFER: usize = 2 * 1024 * 1024;

#[repr(C)]
struct CounterValue {
    status: u32,
    _padding: u32,
    value: i64,
}

#[repr(C)]
struct CounterItem {
    name: *const u16,
    value: CounterValue,
}

#[link(name = "pdh")]
unsafe extern "system" {
    fn PdhOpenQueryW(source: *const u16, user_data: usize, query: *mut *mut c_void) -> u32;
    fn PdhAddEnglishCounterW(
        query: *mut c_void,
        path: *const u16,
        user_data: usize,
        counter: *mut *mut c_void,
    ) -> u32;
    fn PdhCollectQueryData(query: *mut c_void) -> u32;
    fn PdhGetFormattedCounterArrayW(
        counter: *mut c_void,
        format: u32,
        buffer_bytes: *mut u32,
        item_count: *mut u32,
        items: *mut CounterItem,
    ) -> u32;
    fn PdhCloseQuery(query: *mut c_void) -> u32;
}

struct Query(*mut c_void);

impl Drop for Query {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: This query handle is owned by this scope and closed once.
            unsafe { PdhCloseQuery(self.0) };
        }
    }
}

fn belongs_to_pid(instance: &str, pid: u32) -> bool {
    let prefix = format!("pid_{pid}_");
    instance.to_ascii_lowercase().starts_with(&prefix)
}

// The instance pointer must lie inside the PDH-owned output buffer. Limit
// decoding to a short instance name and never place its LUID in a receipt.
unsafe fn instance_name(buffer: &[usize], name: *const u16) -> Option<String> {
    let begin = buffer.as_ptr() as usize;
    let end = begin.checked_add(std::mem::size_of_val(buffer))?;
    let at = name as usize;
    if at < begin || at >= end || !at.is_multiple_of(std::mem::align_of::<u16>()) {
        return None;
    }
    let limit = ((end - at) / 2).min(256);
    let mut chars = Vec::new();
    for i in 0..limit {
        // SAFETY: Every u16 is inside the allocated PDH buffer.
        let ch = unsafe { *name.add(i) };
        if ch == 0 {
            return String::from_utf16(&chars).ok();
        }
        chars.push(ch);
    }
    None
}

/// Collect one PDH counter array (MiB per instance). The instance names are
/// decoded only to classify them; callers must not place them in receipts.
fn collect_mib(path: &str, unavailable: &str) -> Result<Vec<(String, u64)>> {
    let mut query = ptr::null_mut();
    let status = unsafe { PdhOpenQueryW(ptr::null(), 0, &mut query) };
    if status != 0 {
        bail!("Windows GPU performance query unavailable");
    }
    let query = Query(query);

    let path: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    let mut counter = ptr::null_mut();
    let status = unsafe { PdhAddEnglishCounterW(query.0, path.as_ptr(), 0, &mut counter) };
    if status != 0 {
        bail!("{unavailable}");
    }

    for _ in 0..2 {
        if unsafe { PdhCollectQueryData(query.0) } != 0 {
            bail!("Windows GPU counter collection failed");
        }
        thread::sleep(Duration::from_millis(100));
    }

    let mut size = 0_u32;
    let mut count = 0_u32;
    let status = unsafe {
        PdhGetFormattedCounterArrayW(
            counter,
            PDH_FMT_LARGE | PDH_FMT_NOSCALE,
            &mut size,
            &mut count,
            ptr::null_mut(),
        )
    };
    if status != PDH_MORE_DATA {
        bail!("Windows GPU counter enumeration failed");
    }
    ensure!(
        size > 0 && (size as usize) <= MAX_BUFFER,
        "Windows GPU counter output exceeds bound"
    );

    let word = std::mem::size_of::<usize>();
    let mut storage = vec![0usize; (size as usize).div_ceil(word)];
    let status = unsafe {
        PdhGetFormattedCounterArrayW(
            counter,
            PDH_FMT_LARGE | PDH_FMT_NOSCALE,
            &mut size,
            &mut count,
            storage.as_mut_ptr().cast::<CounterItem>(),
        )
    };
    if status != 0 {
        bail!("Windows GPU counter values unavailable");
    }
    ensure!(
        (count as usize) <= (size as usize) / std::mem::size_of::<CounterItem>(),
        "Windows GPU counter items invalid"
    );

    let mut out = Vec::new();
    for i in 0..count as usize {
        // SAFETY: The call reported a validated number of CounterItem records.
        let item = unsafe { &*storage.as_ptr().cast::<CounterItem>().add(i) };
        if item.value.status > 1 || item.value.value < 0 {
            continue;
        }
        let Some(instance) = (unsafe { instance_name(&storage, item.name) }) else {
            continue;
        };
        out.push((instance, (item.value.value as u64) / (1024 * 1024)));
    }
    Ok(out)
}

/// Largest dedicated WDDM allocation (MiB) among GPU adapters for exactly
/// this process. This is a separate OS process-memory measurement; it cannot
/// independently attest tensor or kernel placement on a named GPU.
pub fn largest_dedicated_mib(pid: u32) -> Result<Option<u64>> {
    ensure!(pid > 0, "invalid native child PID");
    let items = collect_mib(
        "\\GPU Process Memory(*)\\Dedicated Usage",
        "Windows GPU dedicated memory counter unavailable",
    )?;
    Ok(items
        .iter()
        .filter(|(instance, _)| belongs_to_pid(instance, pid))
        .map(|(_, mib)| *mib)
        .max())
}

const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32 as i32 as isize;
const KEY_READ: u32 = 0x0002_0019;
const ERROR_NO_MORE_ITEMS: i32 = 259;
const REG_SZ: u32 = 1;
const REG_DWORD: u32 = 4;
const REG_QWORD: u32 = 11;
const MAX_REGISTRY_VALUE: u32 = 64 * 1024;

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegOpenKeyExW(
        key: isize,
        sub_key: *const u16,
        options: u32,
        desired: u32,
        result: *mut isize,
    ) -> i32;
    fn RegEnumKeyExW(
        key: isize,
        index: u32,
        name: *mut u16,
        name_len: *mut u32,
        reserved: *mut u32,
        class: *mut u16,
        class_len: *mut u32,
        last_write: *mut c_void,
    ) -> i32;
    fn RegQueryValueExW(
        key: isize,
        value_name: *const u16,
        reserved: *mut u32,
        kind: *mut u32,
        data: *mut u8,
        data_len: *mut u32,
    ) -> i32;
    fn RegCloseKey(key: isize) -> i32;
}

struct Key(isize);

impl Drop for Key {
    fn drop(&mut self) {
        // SAFETY: This key handle was opened by this module and is closed once.
        unsafe { RegCloseKey(self.0) };
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

fn open_key(parent: isize, sub: &str) -> Option<Key> {
    let mut handle = 0isize;
    let sub = wide(sub);
    // SAFETY: `sub` is NUL-terminated and outlives the call; `handle` is written on success.
    let status = unsafe { RegOpenKeyExW(parent, sub.as_ptr(), 0, KEY_READ, &mut handle) };
    (status == 0).then_some(Key(handle))
}

enum RegValue {
    Number(u64),
    Text(String),
}

fn query_value(key: &Key, name: &str) -> Option<RegValue> {
    let name = wide(name);
    let mut kind = 0u32;
    let mut len = 0u32;
    // SAFETY: A null data pointer asks for the size only.
    let status = unsafe {
        RegQueryValueExW(
            key.0,
            name.as_ptr(),
            ptr::null_mut(),
            &mut kind,
            ptr::null_mut(),
            &mut len,
        )
    };
    if status != 0 || len == 0 || len > MAX_REGISTRY_VALUE {
        return None;
    }
    let mut data = vec![0u8; len as usize];
    // SAFETY: `data` holds `len` bytes, the size the first call reported.
    let status = unsafe {
        RegQueryValueExW(
            key.0,
            name.as_ptr(),
            ptr::null_mut(),
            &mut kind,
            data.as_mut_ptr(),
            &mut len,
        )
    };
    if status != 0 {
        return None;
    }
    data.truncate(len as usize);
    match kind {
        REG_QWORD if data.len() >= 8 => Some(RegValue::Number(u64::from_le_bytes(
            data[..8].try_into().ok()?,
        ))),
        REG_DWORD if data.len() >= 4 => Some(RegValue::Number(u64::from(u32::from_le_bytes(
            data[..4].try_into().ok()?,
        )))),
        REG_SZ => {
            let units: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| u16::from_le_bytes(pair))
                .take_while(|unit| *unit != 0)
                .collect();
            Some(RegValue::Text(String::from_utf16_lossy(&units)))
        }
        _ => None,
    }
}

fn number(key: &Key, name: &str) -> Option<u64> {
    match query_value(key, name)? {
        RegValue::Number(value) => Some(value),
        RegValue::Text(_) => None,
    }
}

fn text(key: &Key, name: &str) -> Option<String> {
    match query_value(key, name)? {
        RegValue::Text(value) => Some(value),
        RegValue::Number(_) => None,
    }
}

/// Adapters the DirectX runtime registered for this boot: (LUID, description,
/// dedicated VRAM in bytes). Entries from earlier boots can linger; the caller
/// keeps only those the live performance counter also lists.
fn registered_adapters() -> Result<Vec<(u64, String, u64)>> {
    let root = open_key(HKEY_LOCAL_MACHINE, "SOFTWARE\\Microsoft\\DirectX")
        .ok_or_else(|| anyhow::anyhow!("DirectX adapter registry key unavailable"))?;
    let mut out = Vec::new();
    for index in 0..256u32 {
        let mut name = [0u16; 256];
        let mut len = name.len() as u32;
        // SAFETY: `name` holds `len` UTF-16 units; the optional outputs are null.
        let status = unsafe {
            RegEnumKeyExW(
                root.0,
                index,
                name.as_mut_ptr(),
                &mut len,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if status == ERROR_NO_MORE_ITEMS {
            break;
        }
        if status != 0 {
            continue;
        }
        let sub = String::from_utf16_lossy(&name[..(len as usize).min(name.len())]);
        let Some(key) = open_key(root.0, &sub) else {
            continue;
        };
        let (Some(luid), Some(description)) =
            (number(&key, "AdapterLuid"), text(&key, "Description"))
        else {
            continue;
        };
        out.push((
            luid,
            description,
            number(&key, "DedicatedVideoMemory").unwrap_or(0),
        ));
    }
    Ok(out)
}

/// LUID encoded in a `GPU Adapter Memory` instance name such as
/// `luid_0x00000000_0x00016b44_phys_0` (high part, low part, physical segment).
fn luid_of_instance(instance: &str) -> Option<u64> {
    let mut parts = instance.strip_prefix("luid_")?.split('_');
    let high = u64::from_str_radix(parts.next()?.strip_prefix("0x")?, 16).ok()?;
    let low = u64::from_str_radix(parts.next()?.strip_prefix("0x")?, 16).ok()?;
    Some((high << 32) | low)
}

/// Every physical adapter present now, with its dedicated VRAM size and the
/// dedicated VRAM in use across all processes, joined on the adapter identity
/// so that each figure names its card. This is the independent cross-check for
/// an engine's own free-VRAM figure, which on some drivers ignores memory held
/// by other processes. Adapters without dedicated memory (the Microsoft Basic
/// Render Driver) are left out; the LUID itself is not returned.
pub fn adapters() -> Result<Vec<crate::run::OsAdapter>> {
    let usage = collect_mib(
        "\\GPU Adapter Memory(*)\\Dedicated Usage",
        "Windows GPU adapter memory counter unavailable",
    )?;
    let mut used = std::collections::HashMap::new();
    for (instance, mib) in usage {
        if let Some(luid) = luid_of_instance(&instance.to_ascii_lowercase()) {
            *used.entry(luid).or_insert(0u64) += mib;
        }
    }
    let mut out: Vec<crate::run::OsAdapter> = registered_adapters()?
        .into_iter()
        .filter(|(luid, _, bytes)| *bytes > 0 && used.contains_key(luid))
        .map(|(luid, name, bytes)| crate::run::OsAdapter {
            name,
            total_mib: bytes / (1024 * 1024),
            used_mib: used.get(&luid).copied().unwrap_or(0),
        })
        .collect();
    out.sort_by_key(|a| std::cmp::Reverse(a.total_mib));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_complete_process_id_without_neighbouring_pid_leak() {
        assert!(belongs_to_pid("pid_123_luid_0xAA_phys_0", 123));
        assert!(belongs_to_pid("PID_123_LUID_0xAA_PHYS_0", 123));
        assert!(!belongs_to_pid("pid_1234_luid_0xAA_phys_0", 123));
        assert!(!belongs_to_pid("pid_12_luid_0xAA_phys_0", 123));
        assert!(!belongs_to_pid("pid_123", 123));
    }
}
