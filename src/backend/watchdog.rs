//! The owned-process memory watchdog: the host RAM floor and Windows commit
//! floor during startup and generation, and child memory statistics.

#[allow(unused_imports)]
use super::managed::*;
#[allow(unused_imports)]
use super::native_log::*;
#[allow(unused_imports)]
use super::process::*;
#[allow(unused_imports)]
use super::smoke::*;
use super::*;

pub(super) fn critical_owned_memory(reading: &Value) -> Option<&'static str> {
    let Some(ram) = reading["physical_available_mib"].as_u64() else {
        return Some("physical RAM availability cannot be measured");
    };
    // Owner decision 2026-11-04: a 2 GiB floor keeps the desktop responsive;
    // everything above it belongs to the models. The commit floor below is
    // what prevents a crash. Same figure as memory_profile::RAM_RESERVE_MIB.
    if ram < crate::memory_profile::ram_floor_mib() {
        return Some(
            "physical RAM fell below the owned-process floor (2 GiB unless TWAROK_RAM_FLOOR_MIB)",
        );
    }
    if reading["os"] == "windows" {
        let Some(headroom) = reading["commit_headroom_mib"].as_u64() else {
            return Some("Windows commit headroom cannot be measured");
        };
        if headroom < 3072 {
            return Some("Windows commit headroom fell below the 3 GiB safety floor");
        }
    } else if reading["os"] == "linux"
        && reading["linux_memory_psi"]["full_avg10_percent"]
            .as_f64()
            .is_some_and(|pct| pct >= 25.0 || (ram < 4096 && pct >= 5.0))
    {
        return Some("Linux memory PSI full stalls exceeded critical threshold");
    }
    None
}

// Monitor only a newly spawned, explicitly owned MoE-cache smoke process.
// Returning an error triggers the existing child cleanup path. Other model
// processes are never searched for, adopted, stopped or reconfigured.
pub(super) async fn watch_owned_moe_memory() -> Result<()> {
    loop {
        sleep(Duration::from_secs(1)).await;
        let reading = tokio::task::spawn_blocking(|| crate::memory::observe(200)).await??;
        if let Some(reason) = critical_owned_memory(&reading) {
            bail!("stopping owned MoE native process: {reason}");
        }
    }
}

// The watchdog must cover native model STARTUP as well as generation. Model
// loading can rapidly fault many SSD-backed pages into physical RAM.
pub(super) async fn monitored_ready<F, G>(ready: F, watchdog: G, enabled: bool) -> Result<()>
where
    F: std::future::Future<Output = Result<()>>,
    G: std::future::Future<Output = Result<()>>,
{
    if enabled {
        tokio::select! {
            result = ready => result,
            pressure = watchdog => pressure,
        }
    } else {
        ready.await
    }
}

/// OS-owned process counters, excluding descendants and GPU allocations.
#[derive(Default)]
pub(super) struct ChildMemoryStats {
    pub(super) peak_rss_kib: Option<u64>,
    pub(super) peak_commit_mib: Option<u64>,
}

pub(super) fn child_memory_stats(child: &Child) -> ChildMemoryStats {
    #[cfg(windows)]
    {
        let Some(handle) = child.raw_handle() else {
            return ChildMemoryStats::default();
        };
        let mut info = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        let ok = unsafe {
            GetProcessMemoryInfo(
                handle,
                &mut info,
                std::mem::size_of::<ProcessMemoryCounters>() as u32,
            )
        };
        if ok != 0 {
            ChildMemoryStats {
                peak_rss_kib: Some((info.peak_working_set_size / 1024) as u64),
                // PSAPI peak PagefileUsage counts process commit, not pages
                // physically written to a pagefile on disk.
                peak_commit_mib: Some((info.peak_pagefile_usage / (1024 * 1024)) as u64),
            }
        } else {
            ChildMemoryStats::default()
        }
    }
    #[cfg(target_os = "linux")]
    {
        let peak_rss_kib = child
            .id()
            .and_then(|pid| fs::read_to_string(format!("/proc/{pid}/status")).ok())
            .and_then(|status| parse_linux_peak_rss(&status));
        ChildMemoryStats {
            peak_rss_kib,
            peak_commit_mib: None,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = child;
        ChildMemoryStats::default()
    }
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn parse_linux_peak_rss(status: &str) -> Option<u64> {
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?;
    let mut parts = value.split_whitespace();
    let kib = parts.next()?.parse::<u64>().ok()?;
    (parts.next() == Some("kB")).then_some(kib)
}
