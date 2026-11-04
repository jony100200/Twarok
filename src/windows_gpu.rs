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

/// Dedicated VRAM in use per physical adapter (MiB), as the OS accounts it
/// across every process, largest first. The adapter identity (LUID) is not
/// returned. This is the independent cross-check for an engine's own free-VRAM
/// figure, which on some drivers ignores memory held by other processes.
pub fn adapters_dedicated_usage_mib() -> Result<Vec<u64>> {
    let items = collect_mib(
        "\\GPU Adapter Memory(*)\\Dedicated Usage",
        "Windows GPU adapter memory counter unavailable",
    )?;
    let mut usage: Vec<u64> = items.into_iter().map(|(_, mib)| mib).collect();
    usage.sort_unstable_by(|a, b| b.cmp(a));
    Ok(usage)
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
