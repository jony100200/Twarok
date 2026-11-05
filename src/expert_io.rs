//! Bounded, model-free file read calibration for future NVMe expert staging.
//! This never starts an inference backend or modifies a model file.
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{self, ErrorKind},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::Instant,
};

const MIB: u64 = 1024 * 1024;
const MAX_TOTAL_MIB: u64 = 1024;
const MAX_WORKERS: usize = 8;
const MAX_BUFFER_MIB: usize = 64;
const MAX_CHUNK_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessIoCounters {
    pub logical_bytes: u64,
    /// None where the OS has no unprivileged per-process physical counter (Windows).
    pub physical_bytes: Option<u64>,
}

/// Read process-level I/O counters from /proc/self/io on Linux.
#[cfg(unix)]
pub fn read_process_io() -> io::Result<ProcessIoCounters> {
    let content = std::fs::read_to_string("/proc/self/io")?;
    let mut logical = None;
    let mut physical = None;
    for line in content.lines() {
        if let Some(val) = line.strip_prefix("rchar:") {
            logical = val.trim().parse::<u64>().ok();
        } else if let Some(val) = line.strip_prefix("read_bytes:") {
            physical = val.trim().parse::<u64>().ok();
        }
    }
    match (logical, physical) {
        (Some(logical_bytes), Some(physical_bytes)) => Ok(ProcessIoCounters {
            logical_bytes,
            physical_bytes: Some(physical_bytes),
        }),
        _ => Err(io::Error::new(
            ErrorKind::InvalidData,
            "missing rchar or read_bytes in /proc/self/io",
        )),
    }
}

/// Windows process I/O counters via `GetProcessIoCounters`.
///
/// `ReadTransferCount` counts bytes requested through ReadFile, including page-cache
/// hits, so it is the LOGICAL counter. Windows has no unprivileged per-process
/// physical-read counter (ETW needs admin; the `\Process(*)\IO Read Bytes/sec`
/// performance counter is the same logical figure), so `physical_bytes` is None.
///
/// No `windows-sys`/`winapi` dependency exists in this crate, so the two kernel32
/// functions are declared directly; both are stable Win32 ABI.
#[cfg(windows)]
pub fn read_process_io() -> io::Result<ProcessIoCounters> {
    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessIoCounters(process: isize, counters: *mut IoCounters) -> i32;
    }
    let mut counters = IoCounters::default();
    // SAFETY: GetCurrentProcess returns a pseudo-handle that needs no closing, and
    // `counters` is a valid, correctly laid out IO_COUNTERS (six u64).
    let ok = unsafe { GetProcessIoCounters(GetCurrentProcess(), &mut counters) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(ProcessIoCounters {
        logical_bytes: counters.read_transfer_count,
        physical_bytes: None,
    })
}

/// Evict the file from the OS page cache using posix_fadvise(POSIX_FADV_DONTNEED) without root.
#[cfg(unix)]
pub fn evict_page_cache(path: &Path) -> io::Result<()> {
    let file = File::open(path)?;
    evict_file_page_cache(&file)
}

/// Evict an open file from the OS page cache using posix_fadvise(POSIX_FADV_DONTNEED) without root.
#[cfg(unix)]
pub fn evict_file_page_cache(file: &File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn posix_fadvise(
            fd: std::os::raw::c_int,
            offset: i64,
            len: i64,
            advise: std::os::raw::c_int,
        ) -> std::os::raw::c_int;
    }
    const POSIX_FADV_DONTNEED: std::os::raw::c_int = 4;
    let ret = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
    if ret != 0 {
        return Err(io::Error::from_raw_os_error(ret));
    }
    Ok(())
}

/// Windows has no unprivileged per-file cache eviction (reads with
/// FILE_FLAG_NO_BUFFERING bypass the cache but do not evict). Use `--unbuffered`.
#[cfg(windows)]
pub fn evict_page_cache(_path: &Path) -> io::Result<()> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "Windows cannot evict a file from the page cache without privileges; use --unbuffered",
    ))
}

/// See [`evict_page_cache`].
#[cfg(windows)]
pub fn evict_file_page_cache(_file: &File) -> io::Result<()> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "Windows cannot evict a file from the page cache without privileges; use --unbuffered",
    ))
}

#[derive(Clone, Copy, Debug)]
pub struct ReadSpan {
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct IoConfig {
    pub chunk_bytes: usize,
    pub workers: usize,
    pub budget_bytes: usize,
    /// Open with FILE_FLAG_NO_BUFFERING (Windows only) and read sector-aligned.
    pub unbuffered: bool,
    /// Caller-measured read-bytes delta of the volume (e.g. LogicalDisk Disk Read Bytes).
    pub volume_read_bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReadTask {
    offset: u64,
    bytes: usize,
}

struct WorkerReport {
    bytes: u64,
    digest: u64,
    operations: usize,
    latencies_us: Vec<u64>,
}

fn plan_spans(
    spans: &[ReadSpan],
    file_len: u64,
    cfg: IoConfig,
) -> Result<(Vec<ReadTask>, usize, u64)> {
    ensure!(
        cfg.chunk_bytes >= 4096 && cfg.chunk_bytes <= MAX_CHUNK_BYTES,
        "chunk bytes must be 4096..=8388608"
    );
    ensure!(
        cfg.workers > 0 && cfg.workers <= MAX_WORKERS,
        "workers must be 1..=8"
    );
    ensure!(
        cfg.budget_bytes >= cfg.chunk_bytes && cfg.budget_bytes <= MAX_BUFFER_MIB * 1024 * 1024,
        "memory budget must fit at least one chunk and be at most 64 MiB"
    );
    ensure!(
        !spans.is_empty() && spans.len() <= 4096,
        "provide 1..=4096 spans"
    );
    let mut tasks = Vec::new();
    let mut total = 0u64;
    for span in spans {
        ensure!(span.bytes > 0, "empty read span");
        let end = span
            .offset
            .checked_add(span.bytes)
            .context("read span overflows")?;
        ensure!(end <= file_len, "read span exceeds file length");
        total = total
            .checked_add(span.bytes)
            .context("total read bytes overflow")?;
        ensure!(
            total <= MAX_TOTAL_MIB * MIB,
            "probe exceeds 1 GiB read ceiling"
        );
        let mut offset = span.offset;
        while offset < end {
            let bytes = ((end - offset).min(cfg.chunk_bytes as u64)) as usize;
            tasks.push(ReadTask { offset, bytes });
            offset += bytes as u64;
        }
    }
    let actual_workers = cfg
        .workers
        .min(cfg.budget_bytes / cfg.chunk_bytes)
        .min(tasks.len());
    Ok((tasks, actual_workers, total))
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

/// Sector alignment for unbuffered I/O. 4096 satisfies both 512 and 4Kn sectors.
const ALIGN: usize = 4096;

fn open_probe_file(path: &Path, unbuffered: bool) -> Result<File> {
    if !unbuffered {
        return File::open(path).context("cannot open probe file");
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
            .context("cannot open probe file unbuffered")
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        bail!("--unbuffered is only implemented on Windows")
    }
}

/// Read one task into `staging` (len >= chunk + 3*ALIGN) and return exactly its bytes.
/// Unbuffered mode rounds offset and length to ALIGN inside an ALIGN-aligned window.
fn read_task<'a>(
    file: &File,
    staging: &'a mut [u8],
    task: ReadTask,
    unbuffered: bool,
) -> io::Result<&'a [u8]> {
    let base = (staging.as_ptr() as usize).wrapping_neg() & (ALIGN - 1);
    if !unbuffered {
        let buf = &mut staging[base..base + task.bytes];
        read_exact_at(file, buf, task.offset)?;
        return Ok(buf);
    }
    let start = task.offset & !(ALIGN as u64 - 1);
    let skew = (task.offset - start) as usize;
    let need = skew + task.bytes;
    let window = need.div_ceil(ALIGN) * ALIGN;
    let buf = &mut staging[base..base + window];
    let mut got = 0;
    while got < need {
        match read_at(file, &mut buf[got..], start + got as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "file shortened during read",
                ))
            }
            Ok(n) => got += n,
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(&buf[skew..skew + task.bytes])
}

#[cfg(windows)]
const PLATFORM_NOTE: &str = "Diagnostic read throughput only; not integrated with native expert execution. Windows: physical reads need the LogicalDisk counter for the volume, run the probe on a quiet disk and compare the volume's Disk Read Bytes delta (pass it as --volume-read-bytes). logical_bytes is GetProcessIoCounters ReadTransferCount and includes page-cache hits. Windows cannot evict a file's cache without privileges; --unbuffered re-opens the probe's own reads with FILE_FLAG_NO_BUFFERING (sector-aligned, cache-bypassing, non-evicting) so the probe measures storage directly; in that mode logical_bytes counts the aligned window.";
#[cfg(not(windows))]
const PLATFORM_NOTE: &str = "Diagnostic read throughput only. OS page-cache hits may dominate; this is not yet integrated with native expert execution.";

fn read_exact_at(file: &File, mut buffer: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buffer.is_empty() {
        match read_at(file, buffer, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "file shortened during read",
                ))
            }
            Ok(n) => {
                offset += n as u64;
                buffer = &mut buffer[n..];
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

// A diagnostic checksum, not a cryptographic integrity proof.
fn chunk_digest(task: ReadTask, buf: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325_u64 ^ task.offset;
    for &b in buf {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^ (task.bytes as u64).rotate_left(19)
}

/// Read all requested bytes through a fixed-size worker buffer per thread.
/// Read results are checksummed in place, not retained, so peak staging buffer
/// capacity is at most workers * chunk_bytes. This uses OS-buffered I/O;
/// physical SSD reads, direct I/O, and GPU residency are NOT established.
pub fn probe(path: &Path, spans: &[ReadSpan], cfg: IoConfig) -> Result<Value> {
    let file = open_probe_file(path, cfg.unbuffered)?;
    let len = file.metadata()?.len();
    let (tasks, workers, planned_bytes) = plan_spans(spans, len, cfg)?;
    let count = tasks.len();
    let tasks = Arc::new(tasks);
    let next = AtomicUsize::new(0);
    let io_before = read_process_io().ok();
    let started = Instant::now();
    let results = thread::scope(|scope| -> Result<Vec<WorkerReport>> {
        let mut joins = Vec::with_capacity(workers);
        for _ in 0..workers {
            let worker_file = file.try_clone()?;
            let tasks = Arc::clone(&tasks);
            let next = &next;
            joins.push(scope.spawn(move || -> io::Result<WorkerReport> {
                let mut staging = vec![0u8; cfg.chunk_bytes + 3 * ALIGN];
                let mut total = 0u64;
                let mut digest = 0u64;
                let mut ops = 0;
                let mut read_latencies_us = Vec::new();
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(task) = tasks.get(index).copied() else {
                        break;
                    };
                    let read_started = Instant::now();
                    let data = read_task(&worker_file, &mut staging, task, cfg.unbuffered)?;
                    read_latencies_us
                        .push(read_started.elapsed().as_micros().min(u64::MAX as u128) as u64);
                    total += task.bytes as u64;
                    digest = digest.wrapping_add(chunk_digest(task, data));
                    ops += 1;
                }
                Ok(WorkerReport {
                    bytes: total,
                    digest,
                    operations: ops,
                    latencies_us: read_latencies_us,
                })
            }));
        }
        let mut output = Vec::with_capacity(workers);
        for join in joins {
            let result = join
                .join()
                .map_err(|_| anyhow::anyhow!("I/O worker panicked"))?;
            output.push(result.context("I/O worker read failed")?);
        }
        Ok(output)
    })?;
    let elapsed = started.elapsed();
    let read_bytes = results.iter().map(|r| r.bytes).sum::<u64>();
    let checksum = results
        .iter()
        .fold(0u64, |acc, item| acc.wrapping_add(item.digest));
    let read_ops = results.iter().map(|r| r.operations).sum::<usize>();
    let mut latencies_us: Vec<u64> = results.into_iter().flat_map(|r| r.latencies_us).collect();
    latencies_us.sort_unstable();
    let percentile = |p: usize| -> u64 {
        let index = (latencies_us.len() * p).div_ceil(100).saturating_sub(1);
        latencies_us[index]
    };
    if read_bytes != planned_bytes || read_ops != count {
        bail!("I/O probe did not complete all planned reads");
    }
    let secs = elapsed.as_secs_f64();
    let io_after = read_process_io().ok();
    let logical_bytes = match (io_before, io_after) {
        (Some(before), Some(after)) => {
            Some(after.logical_bytes.saturating_sub(before.logical_bytes))
        }
        _ => None,
    };
    let os_physical = match (io_before, io_after) {
        (Some(before), Some(after)) => match (before.physical_bytes, after.physical_bytes) {
            (Some(b), Some(a)) => Some(a.saturating_sub(b)),
            _ => None,
        },
        _ => None,
    };
    // A caller-measured volume delta stands in where the OS has no per-process figure.
    let physical_bytes = os_physical.or(cfg.volume_read_bytes);
    let physical_ratio = match (physical_bytes, logical_bytes) {
        (Some(p), Some(l)) if l > 0 => Some(p as f64 / l as f64),
        (Some(_), Some(_)) => Some(0.0),
        _ => None,
    };
    Ok(json!({
        "schema": "twarok.expert_io_probe.v1",
        "read_bytes": read_bytes,
        "read_operations": read_ops,
        "read_latency_us_p50": percentile(50),
        "read_latency_us_p95": percentile(95),
        "checksum64": format!("{checksum:016x}"),
        "elapsed_ms": secs * 1000.0,
        "throughput_mib_s": if secs > 0.0 { (read_bytes as f64 / MIB as f64) / secs } else { 0.0 },
        "requested_workers": cfg.workers,
        "active_workers": workers,
        "chunk_bytes": cfg.chunk_bytes,
        "max_staging_bytes": workers * cfg.chunk_bytes,
        "memory_budget_bytes": cfg.budget_bytes,
        "logical_bytes": logical_bytes,
        "physical_bytes": physical_bytes,
        "physical_ratio": physical_ratio,
        "io_mode": if cfg.unbuffered { "unbuffered_sector_aligned" } else { "os_buffered_random_access" },
        "unbuffered": cfg.unbuffered,
        "volume_read_bytes": cfg.volume_read_bytes,
        "disk_cache_state": "unknown",
        "physical_ssd_bytes": Value::Null,
        "gpu_reads": false,
        "model_execution": false,
        "note": PLATFORM_NOTE
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    use std::{fs, io::Write};
    struct Fixture(std::path::PathBuf);
    impl Fixture {
        fn new(data: &[u8]) -> Self {
            let seed = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path =
                std::env::temp_dir().join(format!("twarok-io-{}-{seed}.bin", std::process::id()));
            let mut file = File::create(&path).unwrap();
            file.write_all(data).unwrap();
            Self(path)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    fn config() -> IoConfig {
        IoConfig {
            chunk_bytes: 4096,
            workers: 4,
            budget_bytes: 8192,
            unbuffered: false,
            volume_read_bytes: None,
        }
    }
    #[test]
    fn bounded_parallel_reads_match_known_chunks() {
        let data = (0..64 * 1024)
            .map(|x| (x * 13 % 251) as u8)
            .collect::<Vec<_>>();
        let fixture = Fixture::new(&data);
        let spans = [
            ReadSpan {
                offset: 13,
                bytes: 15_000,
            },
            ReadSpan {
                offset: 35_000,
                bytes: 14_123,
            },
        ];
        let report = probe(&fixture.0, &spans, config()).unwrap();
        assert_eq!(report["read_bytes"], 29_123);
        assert_eq!(report["active_workers"], 2);
        assert_eq!(report["max_staging_bytes"], 8192);
        assert_eq!(report["read_operations"], 8);
        let mut expected = 0u64;
        for span in spans {
            let mut off = span.offset;
            let end = span.offset + span.bytes;
            while off < end {
                let n = ((end - off).min(4096)) as usize;
                expected = expected.wrapping_add(chunk_digest(
                    ReadTask {
                        offset: off,
                        bytes: n,
                    },
                    &data[off as usize..off as usize + n],
                ));
                off += n as u64;
            }
        }
        assert_eq!(report["checksum64"], format!("{expected:016x}"));
    }
    #[test]
    fn rejects_invalid_requests_before_reading() {
        let f = Fixture::new(&vec![7; 32 * 1024]);
        assert!(probe(
            &f.0,
            &[ReadSpan {
                offset: 32_000,
                bytes: 1_000
            }],
            config()
        )
        .is_err());
        assert!(probe(
            &f.0,
            &[ReadSpan {
                offset: u64::MAX,
                bytes: 20
            }],
            config()
        )
        .is_err());
        assert!(probe(
            &f.0,
            &[ReadSpan {
                offset: 1,
                bytes: 0
            }],
            config()
        )
        .is_err());
        assert!(probe(
            &f.0,
            &[ReadSpan {
                offset: 0,
                bytes: 32
            }],
            IoConfig {
                budget_bytes: 128,
                ..config()
            }
        )
        .is_err());
        assert!(probe(
            &f.0,
            &[ReadSpan {
                offset: 0,
                bytes: 32
            }],
            IoConfig {
                workers: 0,
                ..config()
            }
        )
        .is_err());
    }
    #[test]
    fn process_io_and_eviction_on_synthetic_file() {
        let data = vec![42u8; 128 * 1024];
        let fixture = Fixture::new(&data);
        let _ = evict_page_cache(&fixture.0);
        let report = probe(
            &fixture.0,
            &[ReadSpan {
                offset: 0,
                bytes: 64 * 1024,
            }],
            config(),
        )
        .unwrap();
        assert_eq!(report["read_bytes"], 64 * 1024);
        #[cfg(unix)]
        {
            assert!(report["logical_bytes"].is_number());
            assert!(report["physical_bytes"].is_number());
            assert!(report["physical_ratio"].is_number());
        }
        #[cfg(windows)]
        {
            assert!(report["logical_bytes"].as_u64().unwrap() >= 64 * 1024);
            assert!(report["physical_bytes"].is_null());
            assert!(report["physical_ratio"].is_null());
        }
    }

    #[test]
    fn single_worker_and_partial_final_chunk() {
        let fixture = Fixture::new(&vec![42; 5001]);
        let report = probe(
            &fixture.0,
            &[ReadSpan {
                offset: 0,
                bytes: 5001,
            }],
            IoConfig {
                workers: 1,
                budget_bytes: 4096,
                ..config()
            },
        )
        .unwrap();
        assert_eq!(report["read_operations"], 2);
        assert_eq!(report["active_workers"], 1);
        assert_eq!(report["max_staging_bytes"], 4096);
    }

    #[test]
    fn aligned_reads_match_buffered_and_counters_are_monotonic() {
        let data: Vec<u8> = (0..300_000u32)
            .map(|i| (i.wrapping_mul(31) >> 3) as u8)
            .collect();
        let fixture = Fixture::new(&data);
        let file = File::open(&fixture.0).unwrap();
        let mut a = vec![0u8; 8192 + 3 * ALIGN];
        let mut b = vec![0u8; 8192 + 3 * ALIGN];
        for (offset, bytes) in [(0u64, 4096usize), (5, 5000), (4095, 8192), (299_000, 1000)] {
            let task = ReadTask { offset, bytes };
            let x = read_task(&file, &mut a, task, false).unwrap().to_vec();
            let y = read_task(&file, &mut b, task, true).unwrap().to_vec();
            assert_eq!(x, y);
            assert_eq!(x, &data[offset as usize..offset as usize + bytes]);
        }
        let r1 = read_process_io();
        let task = ReadTask {
            offset: 0,
            bytes: 4096,
        };
        let _ = read_task(&file, &mut a, task, false).unwrap();
        let r2 = read_process_io();
        if let (Ok(r1), Ok(r2)) = (r1, r2) {
            assert!(r2.logical_bytes >= r1.logical_bytes);
        }
    }

    #[test]
    fn volume_delta_fills_physical_when_os_has_none() {
        let fixture = Fixture::new(&vec![7u8; 64 * 1024]);
        let span = [ReadSpan {
            offset: 0,
            bytes: 8192,
        }];
        let cfg = IoConfig {
            volume_read_bytes: Some(4096),
            ..config()
        };
        let report = probe(&fixture.0, &span, cfg).unwrap();
        assert!(report["physical_bytes"].is_number());
        assert_eq!(report["volume_read_bytes"], 4096);
    }

    #[cfg(windows)]
    #[test]
    fn unbuffered_probe_reads_same_checksum() {
        let data: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        let fixture = Fixture::new(&data);
        let span = [ReadSpan {
            offset: 100,
            bytes: 70_000,
        }];
        let buffered = probe(&fixture.0, &span, config()).unwrap();
        let cfg = IoConfig {
            unbuffered: true,
            ..config()
        };
        let direct = probe(&fixture.0, &span, cfg).unwrap();
        assert_eq!(buffered["checksum64"], direct["checksum64"]);
        assert_eq!(direct["io_mode"], "unbuffered_sector_aligned");
    }
}
