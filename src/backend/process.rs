//! Process containment and ownership: job objects on Windows, listener
//! lookups on Windows and Linux, so Twarok stops only what it started.

#[allow(unused_imports)]
use super::managed::*;
#[allow(unused_imports)]
use super::native_log::*;
#[allow(unused_imports)]
use super::smoke::*;
#[allow(unused_imports)]
use super::watchdog::*;
use super::*;

pub(super) fn contain_child(child: &Child) -> Result<ProcessGuard> {
    #[cfg(windows)]
    {
        let Some(handle) = child.raw_handle() else {
            return Ok(ProcessGuard {
                job: std::ptr::null_mut(),
            });
        };
        contain_raw(handle)
    }
    #[cfg(unix)]
    {
        // On Linux/POSIX, a process group killed on drop serves as the counterpart
        // of the Windows Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE), ensuring
        // any child and descendant worker processes are cleanly terminated when the guard drops.
        let pgid = child.id().map(|pid| pid as i32);
        Ok(ProcessGuard { pgid })
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = child;
        Ok(ProcessGuard::empty())
    }
}

pub(super) fn owns_port(child: &Child, port: u16) -> Result<bool> {
    let Some(pid) = child.id() else {
        return Ok(false);
    };
    match port_owner(port)? {
        Some(found) => Ok(found == pid),
        None => {
            #[cfg(any(windows, target_os = "linux"))]
            {
                Ok(false)
            }
            #[cfg(not(any(windows, target_os = "linux")))]
            {
                let _ = pid;
                Ok(false)
            }
        }
    }
}

pub(super) struct ProcessGuard {
    #[cfg(windows)]
    pub(super) job: *mut std::ffi::c_void,
    #[cfg(unix)]
    pub(super) pgid: Option<i32>,
}

impl ProcessGuard {
    #[cfg(not(any(windows, unix)))]
    pub(super) fn empty() -> Self {
        Self {}
    }

    #[allow(dead_code)]
    pub(super) fn armed(&self) -> bool {
        #[cfg(windows)]
        {
            !self.job.is_null()
        }
        #[cfg(unix)]
        {
            self.pgid.is_some()
        }
        #[cfg(not(any(windows, unix)))]
        {
            false
        }
    }
}

impl Drop for ProcessGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.job.is_null() {
                CloseHandle(self.job);
            }
        }
        #[cfg(unix)]
        {
            // Counterpart of Windows Job Object: send SIGTERM to the process group (-pgid)
            // on drop so no orphaned engine worker processes persist.
            if let Some(pgid) = self.pgid {
                if pgid > 1 {
                    unsafe {
                        kill(-pgid, SIGTERM);
                    }
                }
            }
        }
    }
}

#[cfg(unix)]
unsafe extern "C" {
    pub(super) fn prctl(option: i32, arg2: u64, arg3: u64, arg4: u64, arg5: u64) -> i32;
    pub(super) fn kill(pid: i32, sig: i32) -> i32;
}
#[cfg(unix)]
const SIGTERM: i32 = 15;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    pub(super) fn CreateJobObjectW(
        attrs: *mut std::ffi::c_void,
        name: *const u16,
    ) -> *mut std::ffi::c_void;
    pub(super) fn SetInformationJobObject(
        job: *mut std::ffi::c_void,
        class: i32,
        info: *const std::ffi::c_void,
        len: u32,
    ) -> i32;
    pub(super) fn AssignProcessToJobObject(
        job: *mut std::ffi::c_void,
        process: *mut std::ffi::c_void,
    ) -> i32;
    pub(super) fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
}

#[cfg(windows)]
#[repr(C)]
pub(super) struct ProcessMemoryCounters {
    pub(super) cb: u32,
    pub(super) page_fault_count: u32,
    pub(super) peak_working_set_size: usize,
    pub(super) working_set_size: usize,
    pub(super) quota_peak_paged_pool_usage: usize,
    pub(super) quota_paged_pool_usage: usize,
    pub(super) quota_peak_non_paged_pool_usage: usize,
    pub(super) quota_non_paged_pool_usage: usize,
    pub(super) pagefile_usage: usize,
    pub(super) peak_pagefile_usage: usize,
}

#[cfg(windows)]
#[link(name = "psapi")]
unsafe extern "system" {
    pub(super) fn GetProcessMemoryInfo(
        process: *mut std::ffi::c_void,
        counters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
}

#[cfg(windows)]
#[link(name = "iphlpapi")]
unsafe extern "system" {
    pub(super) fn GetExtendedTcpTable(
        table: *mut std::ffi::c_void,
        size: *mut u32,
        order: i32,
        family: u32,
        class: i32,
        reserved: u32,
    ) -> u32;
}

#[cfg(windows)]
pub(super) fn contain_raw(process: std::os::windows::io::RawHandle) -> Result<ProcessGuard> {
    #[repr(C)]
    struct BasicLimit {
        per_process_user_time: i64,
        per_job_user_time: i64,
        limit_flags: u32,
        _pad0: u32,
        min_ws: usize,
        max_ws: usize,
        active_process_limit: u32,
        _pad1: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }
    #[repr(C)]
    struct IoCounters {
        reads: u64,
        writes: u64,
        other: u64,
        read_bytes: u64,
        write_bytes: u64,
        other_bytes: u64,
    }
    #[repr(C)]
    struct ExtendedLimit {
        basic: BasicLimit,
        io: IoCounters,
        process_memory: usize,
        job_memory: usize,
        peak_process: usize,
        peak_job: usize,
    }

    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
    unsafe {
        let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
        if job.is_null() {
            return Ok(ProcessGuard {
                job: std::ptr::null_mut(),
            });
        }
        let mut info = ExtendedLimit {
            basic: BasicLimit {
                per_process_user_time: 0,
                per_job_user_time: 0,
                limit_flags: JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
                _pad0: 0,
                min_ws: 0,
                max_ws: 0,
                active_process_limit: 0,
                _pad1: 0,
                affinity: 0,
                priority_class: 0,
                scheduling_class: 0,
            },
            io: IoCounters {
                reads: 0,
                writes: 0,
                other: 0,
                read_bytes: 0,
                write_bytes: 0,
                other_bytes: 0,
            },
            process_memory: 0,
            job_memory: 0,
            peak_process: 0,
            peak_job: 0,
        };
        let configured = SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            &mut info as *mut ExtendedLimit as *const std::ffi::c_void,
            std::mem::size_of::<ExtendedLimit>() as u32,
        );
        if configured == 0 || AssignProcessToJobObject(job, process) == 0 {
            CloseHandle(job);
            return Ok(ProcessGuard {
                job: std::ptr::null_mut(),
            });
        }
        Ok(ProcessGuard { job })
    }
}

pub(super) fn port_owner(port: u16) -> Result<Option<u32>> {
    #[cfg(windows)]
    {
        windows_listener_pid(port)
    }
    #[cfg(target_os = "linux")]
    {
        linux_listener_pid(port)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = port;
        Ok(None)
    }
}

#[cfg(windows)]
pub(super) fn windows_listener_pid(port: u16) -> Result<Option<u32>> {
    #[repr(C)]
    struct Row {
        state: u32,
        local_addr: u32,
        local_port: u32,
        remote_addr: u32,
        remote_port: u32,
        owning_pid: u32,
    }
    const AF_INET: u32 = 2;
    const TCP_TABLE_OWNER_PID_LISTENER: i32 = 3;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    unsafe {
        let mut size = 0u32;
        let first = GetExtendedTcpTable(
            std::ptr::null_mut(),
            &mut size,
            0,
            AF_INET,
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        );
        if first != ERROR_INSUFFICIENT_BUFFER && first != 0 {
            bail!("cannot inspect the loopback listener");
        }
        let mut buffer = vec![0u8; size as usize];
        let status = GetExtendedTcpTable(
            buffer.as_mut_ptr() as *mut std::ffi::c_void,
            &mut size,
            0,
            AF_INET,
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        );
        if status != 0 {
            bail!("cannot inspect the loopback listener");
        }
        if buffer.len() < 4 {
            return Ok(None);
        }
        let count = u32::from_le_bytes(buffer[..4].try_into().unwrap_or([0; 4])) as usize;
        let rows = &buffer[4..];
        let row_size = std::mem::size_of::<Row>();
        for index in 0..count {
            let start = index * row_size;
            let end = start + row_size;
            if end > rows.len() {
                break;
            }
            let row: Row = std::ptr::read_unaligned(rows[start..end].as_ptr() as *const Row);
            let found = u16::from_be((row.local_port & 0xFFFF) as u16);
            let loopback = u32::from_le_bytes([127, 0, 0, 1]);
            if found == port && row.local_addr == loopback {
                return Ok(Some(row.owning_pid));
            }
        }
        Ok(None)
    }
}

#[cfg(target_os = "linux")]
pub(super) fn linux_listener_pid(port: u16) -> Result<Option<u32>> {
    let text = fs::read_to_string("/proc/net/tcp").context("cannot inspect loopback listeners")?;
    let needle = format!("0100007F:{port:04X}");
    for line in text.lines().skip(1) {
        let mut fields = line.split_whitespace();
        let Some(local) = fields.nth(1) else {
            continue;
        };
        if !local.eq_ignore_ascii_case(&needle) {
            continue;
        }
        let Some(inode) = fields.nth(7) else {
            continue;
        };
        if let Some(pid) = linux_pid_for_socket(inode) {
            return Ok(Some(pid));
        }
    }
    Ok(None)
}

#[cfg(target_os = "linux")]
pub(super) fn linux_pid_for_socket(inode: &str) -> Option<u32> {
    let target = format!("socket:[{inode}]");
    let proc = fs::read_dir("/proc").ok()?;
    for entry in proc.flatten() {
        let name = entry.file_name();
        let Ok(pid) = name.to_string_lossy().parse::<u32>() else {
            continue;
        };
        let fd_dir = entry.path().join("fd");
        let fds = fs::read_dir(fd_dir).ok();
        let Some(fds) = fds else {
            continue;
        };
        for fd in fds.flatten() {
            if fs::read_link(fd.path())
                .ok()
                .and_then(|path| path.to_str().map(str::to_string))
                == Some(target.clone())
            {
                return Some(pid);
            }
        }
    }
    None
}
