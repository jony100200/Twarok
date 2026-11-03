//! Read-only, bounded memory-pressure observations for an ordinary desktop.
//! This never inspects a model, changes paging configuration or controls other processes.
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::time::Duration;

#[cfg(windows)]
const MIB: u64 = 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct Snapshot {
    physical_total_mib: u64,
    physical_available_mib: u64,
    committed_mib: Option<u64>,
    commit_limit_mib: Option<u64>,
    swap_used_mib: Option<u64>,
}

#[derive(Default)]
struct Rates {
    page_in: Option<f64>,
    page_read: Option<f64>,
    page_out: Option<f64>,
    psi_some: Option<f64>,
    psi_full: Option<f64>,
}

fn ratio(used: Option<u64>, limit: Option<u64>) -> Option<f64> {
    match (used, limit) {
        (Some(u), Some(l)) if l > 0 => Some((u as f64 / l as f64) * 100.0),
        _ => None,
    }
}

fn report(os: &str, sample_ms: u64, s: Snapshot, rates: Rates) -> Value {
    let headroom = s
        .commit_limit_mib
        .and_then(|limit| s.committed_mib.map(|used| limit.saturating_sub(used)));
    let usage = ratio(s.committed_mib, s.commit_limit_mib);
    json!({
        "schema": "twarok.memory_pressure.v1",
        "os": os,
        "sample_ms": sample_ms,
        "physical_total_mib": s.physical_total_mib,
        "physical_available_mib": s.physical_available_mib,
        "committed_mib": s.committed_mib,
        "commit_limit_mib": s.commit_limit_mib,
        "commit_headroom_mib": headroom,
        "commit_usage_percent": usage,
        "swap_used_mib": s.swap_used_mib,
        "paging": {
            "page_input_metric": if os == "windows" { "Windows Memory Pages Input/sec" } else { "Linux /proc/vmstat pgmajfault/sec" },
            "page_inputs_per_second": rates.page_in,
            "page_reads_per_second": rates.page_read,
            "page_outputs_per_second": rates.page_out
        },
        "linux_memory_psi": {
            "some_avg10_percent": rates.psi_some,
            "full_avg10_percent": rates.psi_full
        },
        "signals": {
            "low_available_ram": s.physical_available_mib < 4096,
            "high_commit_usage": if os == "windows" {usage.map(|pct| pct >= 85.0)} else {None},
            "high_disk_backed_page_input": rates.page_in.map(|rate| rate >= 100.0)
        },
        "note": "Read-only operating system observation. Physical available RAM, private commit, file-backed memory and disk-backed paging are different. Windows Pages Input/sec and Linux pgmajfault/sec are DIFFERENT measurements, not directly comparable. Hard faults include file-backed I/O and cannot independently identify which application caused disk reads. Linux Committed_AS can exceed CommitLimit under overcommit policy and is not an enforceable reservation. Thresholds are diagnostic flags, not proof of insufficient RAM or a model fault. No model, process identity, path or user prompt is collected."
    })
}

pub fn observe(sample_ms: u64) -> Result<Value> {
    ensure!(
        (200..=5000).contains(&sample_ms),
        "sample_ms must be 200..5000"
    );
    let delay = Duration::from_millis(sample_ms);
    #[cfg(windows)]
    return windows::observe(delay, sample_ms);
    #[cfg(target_os = "linux")]
    return linux::observe(delay, sample_ms);
    #[cfg(not(any(windows, target_os = "linux")))]
    anyhow::bail!("memory doctor currently supports Windows and Linux");
}

#[cfg(windows)]
mod windows {
    use super::*;
    use anyhow::{bail, Context};
    use std::ffi::c_void;
    use std::ptr;
    use std::thread;

    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[repr(C)]
    struct PerformanceInformation {
        size: u32,
        commit_total: usize,
        commit_limit: usize,
        commit_peak: usize,
        physical_total: usize,
        physical_available: usize,
        system_cache: usize,
        kernel_total: usize,
        kernel_paged: usize,
        kernel_nonpaged: usize,
        page_size: usize,
        handle_count: u32,
        process_count: u32,
        thread_count: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }
    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetPerformanceInfo(info: *mut PerformanceInformation, size: u32) -> i32;
    }

    fn snapshot() -> Result<Snapshot> {
        let mut memory = MemoryStatus {
            length: std::mem::size_of::<MemoryStatus>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        let mut perf: PerformanceInformation = unsafe { std::mem::zeroed() };
        perf.size = std::mem::size_of::<PerformanceInformation>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut memory) } == 0 {
            bail!("Windows physical memory status unavailable");
        }
        if unsafe { GetPerformanceInfo(&mut perf, perf.size) } == 0 || perf.page_size == 0 {
            bail!("Windows commit information unavailable");
        }
        let pages_to_mib = |pages: usize| -> Result<u64> {
            let bytes = (pages as u64)
                .checked_mul(perf.page_size as u64)
                .context("Windows memory counter overflow")?;
            Ok(bytes / MIB)
        };
        Ok(Snapshot {
            physical_total_mib: memory.total_phys / MIB,
            physical_available_mib: memory.avail_phys / MIB,
            committed_mib: Some(pages_to_mib(perf.commit_total)?),
            commit_limit_mib: Some(pages_to_mib(perf.commit_limit)?),
            swap_used_mib: None, // GlobalMemoryStatusEx pagefile values do not report used swap.
        })
    }

    const PDH_FMT_DOUBLE: u32 = 0x00000200;
    #[repr(C)]
    #[derive(Default)]
    struct CounterValue {
        status: u32,
        _padding: u32,
        value: f64,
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
        fn PdhGetFormattedCounterValue(
            counter: *mut c_void,
            format: u32,
            value_type: *mut u32,
            value: *mut CounterValue,
        ) -> u32;
        fn PdhCloseQuery(query: *mut c_void) -> u32;
    }
    struct Query(*mut c_void);
    impl Drop for Query {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Query owns this handle and closes it exactly once.
                unsafe { PdhCloseQuery(self.0) };
            }
        }
    }

    fn rates(delay: Duration) -> [Option<f64>; 3] {
        let mut handle = ptr::null_mut();
        if unsafe { PdhOpenQueryW(ptr::null(), 0, &mut handle) } != 0 {
            thread::sleep(delay);
            return [None; 3];
        }
        let query = Query(handle);
        let paths = [
            r"\Memory\Pages Input/sec",
            r"\Memory\Page Reads/sec",
            r"\Memory\Pages Output/sec",
        ];
        let counters: Vec<Option<*mut c_void>> = paths
            .iter()
            .map(|path| {
                let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
                let mut counter = ptr::null_mut();
                if unsafe { PdhAddEnglishCounterW(query.0, wide.as_ptr(), 0, &mut counter) } == 0 {
                    Some(counter)
                } else {
                    None
                }
            })
            .collect();
        if unsafe { PdhCollectQueryData(query.0) } != 0 {
            thread::sleep(delay);
            return [None; 3];
        }
        thread::sleep(delay);
        if unsafe { PdhCollectQueryData(query.0) } != 0 {
            return [None; 3];
        }
        let mut result = [None; 3];
        for (i, counter) in counters.into_iter().enumerate() {
            if let Some(counter) = counter {
                let mut value = CounterValue::default();
                let status = unsafe {
                    PdhGetFormattedCounterValue(
                        counter,
                        PDH_FMT_DOUBLE,
                        ptr::null_mut(),
                        &mut value,
                    )
                };
                if status == 0 && value.status <= 1 && value.value.is_finite() && value.value >= 0.0
                {
                    result[i] = Some(value.value);
                }
            }
        }
        result
    }

    pub(super) fn observe(delay: Duration, sample_ms: u64) -> Result<Value> {
        let values = rates(delay);
        let sample = snapshot()?;
        Ok(report(
            "windows",
            sample_ms,
            sample,
            Rates {
                page_in: values[0],
                page_read: values[1],
                page_out: values[2],
                ..Rates::default()
            },
        ))
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use anyhow::{Context, Result};
    use std::{fs, thread};

    fn bounded_read(path: &str) -> Result<String> {
        let file =
            fs::read(path).with_context(|| format!("system memory counter unavailable: {path}"))?;
        ensure!(
            file.len() <= 128 * 1024,
            "system memory counters exceed bound"
        );
        String::from_utf8(file).context("invalid system memory counter encoding")
    }

    fn field(data: &str, key: &str) -> Option<u64> {
        data.lines().find_map(|line| {
            let (name, value) = line.split_once(':').or_else(|| line.split_once(' '))?;
            (name == key)
                .then(|| {
                    value
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                })
                .flatten()
        })
    }

    fn snapshot() -> Result<Snapshot> {
        let data = bounded_read("/proc/meminfo")?;
        let kib =
            |key| field(&data, key).with_context(|| format!("missing Linux memory counter: {key}"));
        let swap = kib("SwapTotal")?.saturating_sub(kib("SwapFree")?);
        Ok(Snapshot {
            physical_total_mib: kib("MemTotal")? / 1024,
            physical_available_mib: kib("MemAvailable")? / 1024,
            committed_mib: Some(kib("Committed_AS")? / 1024),
            commit_limit_mib: Some(kib("CommitLimit")? / 1024),
            swap_used_mib: Some(swap / 1024),
        })
    }

    fn vmstat_field(data: &str, key: &str) -> Option<u64> {
        data.lines().find_map(|line| {
            let mut values = line.split_whitespace();
            (values.next() == Some(key))
                .then(|| values.next().and_then(|v| v.parse::<u64>().ok()))
                .flatten()
        })
    }

    fn psi(data: &str, key: &str) -> Option<f64> {
        let line = data.lines().find(|line| line.starts_with(key))?;
        line.split_whitespace().find_map(|p| {
            p.strip_prefix("avg10=")
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
        })
    }

    pub(super) fn observe(delay: Duration, sample_ms: u64) -> Result<Value> {
        let before = bounded_read("/proc/vmstat")?;
        thread::sleep(delay);
        let after = bounded_read("/proc/vmstat")?;
        let seconds = sample_ms as f64 / 1000.0;
        let rate = |name| match (vmstat_field(&before, name), vmstat_field(&after, name)) {
            (Some(a), Some(b)) if b >= a => Some((b - a) as f64 / seconds),
            _ => None,
        };
        let pressure = bounded_read("/proc/pressure/memory").ok();
        Ok(report(
            "linux",
            sample_ms,
            snapshot()?,
            Rates {
                page_in: rate("pgmajfault"),
                page_out: rate("pswpout"),
                psi_some: pressure.as_deref().and_then(|text| psi(text, "some ")),
                psi_full: pressure.as_deref().and_then(|text| psi(text, "full ")),
                ..Rates::default()
            },
        ))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn parses_linux_meminfo_and_swap_counter() {
            let input = "MemTotal:       32000000 kB\nMemAvailable:    18000000 kB\nCommitted_AS:     20000000 kB\n";
            assert_eq!(field(input, "MemTotal"), Some(32_000_000));
            assert_eq!(field(input, "Committed_AS"), Some(20_000_000));
            assert_eq!(field(input, "Missing"), None);
        }
        #[test]
        fn parses_linux_vmstat_and_psi() {
            assert_eq!(
                vmstat_field("pgmajfault 123\npswpout 4\n", "pgmajfault"),
                Some(123)
            );
            assert_eq!(
                psi(
                    "some avg10=3.50 avg60=2.50 total=120\nfull avg10=0.25 avg60=0.1 total=2\n",
                    "full "
                ),
                Some(0.25)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn commit_ratio_and_headroom_do_not_confuse_physical_ram() {
        assert_eq!(ratio(Some(75), Some(100)), Some(75.0));
        assert_eq!(ratio(Some(0), Some(0)), None);
        let data = report(
            "windows",
            1000,
            Snapshot {
                physical_total_mib: 32_000,
                physical_available_mib: 10_000,
                committed_mib: Some(69_000),
                commit_limit_mib: Some(80_000),
                swap_used_mib: None,
            },
            Rates {
                page_in: Some(1000.0),
                page_read: Some(200.0),
                page_out: Some(0.0),
                ..Rates::default()
            },
        );
        assert_eq!(data["commit_headroom_mib"], 11_000);
        assert_eq!(data["signals"]["low_available_ram"], false);
        assert_eq!(data["signals"]["high_commit_usage"], true);
        assert_eq!(data["signals"]["high_disk_backed_page_input"], true);
        assert!(!data.to_string().contains("model.gguf"));
    }
    #[test]
    fn sampling_interval_is_bounded() {
        assert!(observe(0).is_err());
        assert!(observe(100).is_err());
        assert!(observe(5001).is_err());
    }
}
