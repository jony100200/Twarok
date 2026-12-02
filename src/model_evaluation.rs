//! Pure-Rust inference evaluation harness: coding, JSON tool-call, general reasoning,
//! concurrent batched prompts, and OS memory / SSD read telemetry on loopback endpoints.
use anyhow::{bail, ensure, Context, Result};
use reqwest::{Client, Url};
use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use std::fs;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct EvalOptions {
    pub url: String,
    pub model: String,
    pub max_tokens: u16,
    pub concurrency: usize,
    pub timeout_seconds: u64,
    pub pid: Option<u32>,
}

#[derive(Clone, Debug)]
struct PromptSpec {
    name: &'static str,
    prompt: &'static str,
    expect_json: bool,
}

const SUITE: &[PromptSpec] = &[
    PromptSpec {
        name: "coding",
        prompt: "Write a concise, bug-free Rust function `fn binary_search(nums: &[i32], target: i32) -> Option<usize>` and explain it in two sentences.",
        expect_json: false,
    },
    PromptSpec {
        name: "json_tool_call",
        prompt: "Reply with ONLY valid JSON (no markdown fences) matching: {\"tool\":\"read_file\",\"path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":40}",
        expect_json: true,
    },
    PromptSpec {
        name: "general_reasoning",
        prompt: "Explain in four clear sentences how keeping hot MoE experts in VRAM and warm experts in bounded RAM with parallel pread reduces SSD pressure.",
        expect_json: false,
    },
];

const BATCH_PROMPTS: &[&str] = &[
    "Give three concise bullet points on why binary search is O(log n).",
    "Give three concise bullet points on how LRU eviction preserves hot weights.",
    "Give three concise bullet points on why sequential coalesced NVMe reads beat random 4K faults.",
    "Give three concise bullet points on how batched prefill amortizes MoE weight loads.",
];

fn validate_loopback(raw: &str) -> Result<Url> {
    let url = Url::parse(raw).context("invalid endpoint URL")?;
    ensure!(url.scheme() == "http", "endpoint must use local HTTP");
    ensure!(
        matches!(url.host_str(), Some("127.0.0.1" | "::1" | "[::1]")),
        "endpoint must be numeric loopback"
    );
    Ok(url)
}

#[cfg(target_os = "linux")]
pub fn read_proc_stats(pid: u32) -> Value {
    let status = fs::read_to_string(format!("/proc/{pid}/status")).ok();
    let io_text = fs::read_to_string(format!("/proc/{pid}/io")).ok();
    let parse_kib = |key: &str| -> Option<u64> {
        status.as_ref()?.lines().find_map(|line| {
            let rest = line.strip_prefix(key)?;
            let mut parts = rest.split_whitespace();
            let val = parts.next()?.parse::<u64>().ok()?;
            (parts.next() == Some("kB")).then_some(val / 1024)
        })
    };
    let parse_io = |key: &str| -> Option<u64> {
        io_text
            .as_ref()?
            .lines()
            .find_map(|line| line.strip_prefix(key)?.trim().parse::<u64>().ok())
    };
    let device = model_device_stats(pid);
    json!({
        "pid": pid,
        "rss_mib": parse_kib("VmRSS:"),
        "peak_rss_mib": parse_kib("VmHWM:"),
        "swap_mib": parse_kib("VmSwap:"),
        "io_rchar_bytes": parse_io("rchar:"),
        "io_read_bytes": parse_io("read_bytes:"),
        "model_device": device.as_ref().map(|d| d.device.clone()),
        "model_filesystem": device.as_ref().map(|d| d.fstype.clone()),
        "model_device_read_bytes": device.as_ref().map(|d| d.read_bytes),
    })
}

/// Block device that holds the model file of a running backend, with its lifetime read counter.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub struct ModelDeviceStats {
    pub device: String,
    pub fstype: String,
    pub read_bytes: u64,
}

/// The model path of a llama.cpp-compatible backend command line (`-m` / `--model`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn model_path_from_cmdline(cmdline: &[u8]) -> Option<String> {
    let mut args = cmdline
        .split(|b| *b == 0)
        .map(|a| String::from_utf8_lossy(a).into_owned());
    while let Some(arg) = args.next() {
        if arg == "-m" || arg == "--model" {
            return args.next().filter(|p| !p.is_empty());
        }
        if let Some(path) = arg.strip_prefix("--model=") {
            return Some(path.to_owned());
        }
    }
    None
}

/// Mount source and filesystem type of the longest mount point that contains `path`,
/// from the text of `/proc/<pid>/mountinfo`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn mount_source_for(path: &str, mountinfo: &str) -> Option<(String, String)> {
    let mut best: Option<(usize, String, String)> = None;
    for line in mountinfo.lines() {
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };
        let Some(mount_point) = left.split_whitespace().nth(4) else {
            continue;
        };
        let mount_point = mount_point.replace("\\040", " ");
        let mut tail = right.split_whitespace();
        let (Some(fstype), Some(source)) = (tail.next(), tail.next()) else {
            continue;
        };
        let inside = path == mount_point
            || mount_point == "/"
            || path
                .strip_prefix(mount_point.as_str())
                .is_some_and(|rest| rest.starts_with('/'));
        if inside && best.as_ref().is_none_or(|b| mount_point.len() >= b.0) {
            best = Some((mount_point.len(), source.to_owned(), fstype.to_owned()));
        }
    }
    best.map(|(_, source, fstype)| (source, fstype))
}

/// Bytes read from block device `device` (for example `nvme0n1p2`) since boot, from the text of
/// `/proc/diskstats`. The sector unit of that file is always 512 bytes.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn diskstats_read_bytes(diskstats: &str, device: &str) -> Option<u64> {
    diskstats.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        (fields.nth(2)? == device).then_some(())?;
        fields.nth(2)?.parse::<u64>().ok()?.checked_mul(512)
    })
}

/// True when reads on this filesystem are done by a userspace helper, so the reading process's own
/// `/proc/<pid>/io` `read_bytes` does not count them.
pub fn is_userspace_filesystem(fstype: &str) -> bool {
    fstype.starts_with("fuse")
}

#[cfg(target_os = "linux")]
fn model_device_stats(pid: u32) -> Option<ModelDeviceStats> {
    let cmdline = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    let model = model_path_from_cmdline(&cmdline)?;
    let model = fs::canonicalize(&model).ok()?;
    let mountinfo = fs::read_to_string(format!("/proc/{pid}/mountinfo")).ok()?;
    let (source, fstype) = mount_source_for(model.to_str()?, &mountinfo)?;
    let device = source.strip_prefix("/dev/")?.to_owned();
    let diskstats = fs::read_to_string("/proc/diskstats").ok()?;
    let read_bytes = diskstats_read_bytes(&diskstats, &device)?;
    Some(ModelDeviceStats {
        device,
        fstype,
        read_bytes,
    })
}

/// Disk-read deltas between two `read_proc_stats` snapshots. The device counter covers every read on
/// the model's block device; the process counter misses reads done by a userspace filesystem helper.
pub fn disk_read_deltas(before: Option<&Value>, after: Option<&Value>) -> Value {
    let delta = |key: &str| -> Option<u64> {
        let a = before?[key].as_u64()?;
        let b = after?[key].as_u64()?;
        Some(b.saturating_sub(a))
    };
    let process = delta("io_read_bytes");
    let device = delta("model_device_read_bytes");
    let fstype = after.and_then(|p| p["model_filesystem"].as_str());
    let userspace_fs = fstype.is_some_and(is_userspace_filesystem);
    json!({
        "process_read_bytes_delta": process,
        "model_device": after.map(|p| p["model_device"].clone()),
        "model_filesystem": fstype,
        "model_device_read_bytes_delta": device,
        "process_counter_reliable": !userspace_fs,
        "best_read_bytes_delta": if userspace_fs { device } else { device.or(process) },
    })
}

#[cfg(not(target_os = "linux"))]
pub fn read_proc_stats(pid: u32) -> Value {
    json!({ "pid": pid })
}

async fn send_completion(
    client: &Client,
    endpoint: &Url,
    model: &str,
    prompt: &str,
    max_tokens: u16,
) -> Result<Value> {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false,
    });
    let started = Instant::now();
    let resp = client
        .post(endpoint.clone())
        .json(&body)
        .send()
        .await
        .context("completion request failed")?;
    let status = resp.status();
    let text = resp.text().await.context("reading completion body")?;
    ensure!(
        status.is_success(),
        "completion failed with {status}: {text}"
    );
    let parsed: Value = serde_json::from_str(&text).context("invalid JSON response")?;
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    let content = parsed["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let timings = &parsed["timings"];
    let prompt_n = timings["prompt_n"]
        .as_u64()
        .or_else(|| parsed["usage"]["prompt_tokens"].as_u64());
    let predicted_n = timings["predicted_n"]
        .as_u64()
        .or_else(|| parsed["usage"]["completion_tokens"].as_u64());
    Ok(json!({
        "wall_ms": wall_ms,
        "prompt_tokens": prompt_n,
        "completion_tokens": predicted_n,
        "prompt_ms": timings["prompt_ms"],
        "predicted_ms": timings["predicted_ms"],
        "prompt_per_second": timings["prompt_per_second"],
        "predicted_per_second": timings["predicted_per_second"],
        "content_chars": content.chars().count(),
        "content_preview": content.chars().take(240).collect::<String>(),
        "raw_content": content,
    }))
}

fn validate_json_tool_call(raw: &str) -> bool {
    let trimmed = raw.trim();
    let candidate = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(trimmed);
    serde_json::from_str::<Value>(candidate)
        .ok()
        .is_some_and(|v| v["tool"].is_string() && v["path"].is_string())
}

pub async fn run(options: EvalOptions) -> Result<Value> {
    let base = validate_loopback(&options.url)?;
    let endpoint = base
        .join("/v1/chat/completions")
        .context("building /v1/chat/completions URL")?;
    ensure!(
        (1..=16).contains(&options.concurrency),
        "concurrency must be 1..16"
    );
    ensure!(
        (10..=1800).contains(&options.timeout_seconds),
        "timeout must be 10..1800 seconds"
    );
    let client = Client::builder()
        .timeout(Duration::from_secs(options.timeout_seconds))
        .build()?;

    let proc_before = options.pid.map(read_proc_stats);
    let mem_before = crate::memory::observe(100).ok();

    let mut prompt_results = Vec::with_capacity(SUITE.len());
    for spec in SUITE {
        let mut res = send_completion(
            &client,
            &endpoint,
            &options.model,
            spec.prompt,
            options.max_tokens,
        )
        .await?;
        let content = res["raw_content"].as_str().unwrap_or("").to_string();
        if let Some(obj) = res.as_object_mut() {
            obj.remove("raw_content");
            obj.insert("name".into(), json!(spec.name));
            if spec.expect_json {
                obj.insert(
                    "valid_json_tool_call".into(),
                    json!(validate_json_tool_call(&content)),
                );
            }
        }
        prompt_results.push(res);
    }

    let batch_started = Instant::now();
    let mut set = tokio::task::JoinSet::new();
    for idx in 0..options.concurrency {
        let client_c = client.clone();
        let url_c = endpoint.clone();
        let model_c = options.model.clone();
        let max_t = options.max_tokens;
        let prompt = BATCH_PROMPTS[idx % BATCH_PROMPTS.len()];
        set.spawn(async move { send_completion(&client_c, &url_c, &model_c, prompt, max_t).await });
    }
    let mut batch_items = Vec::with_capacity(options.concurrency);
    let mut batch_prompt_tokens = 0_u64;
    let mut batch_completion_tokens = 0_u64;
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok(mut item)) => {
                batch_prompt_tokens += item["prompt_tokens"].as_u64().unwrap_or(0);
                batch_completion_tokens += item["completion_tokens"].as_u64().unwrap_or(0);
                if let Some(obj) = item.as_object_mut() {
                    obj.remove("raw_content");
                }
                batch_items.push(item);
            }
            Ok(Err(e)) => bail!("concurrent eval request failed: {e:#}"),
            Err(e) => bail!("concurrent eval join error: {e}"),
        }
    }
    let batch_wall_s = batch_started.elapsed().as_secs_f64();

    let proc_after = options.pid.map(read_proc_stats);
    let mem_after = crate::memory::observe(100).ok();

    let disk_reads = disk_read_deltas(proc_before.as_ref(), proc_after.as_ref());
    let io_delta_bytes = disk_reads["best_read_bytes_delta"].as_u64();

    Ok(json!({
        "schema": "twarok.eval.v1",
        "prompts": prompt_results,
        "concurrent_batch": {
            "concurrency": options.concurrency,
            "wall_seconds": batch_wall_s,
            "total_prompt_tokens": batch_prompt_tokens,
            "total_completion_tokens": batch_completion_tokens,
            "aggregate_decode_tok_s": if batch_wall_s > 0.0 { batch_completion_tokens as f64 / batch_wall_s } else { 0.0 },
            "items": batch_items,
        },
        "process_before": proc_before,
        "process_after": proc_after,
        "physical_disk_read_bytes_delta": io_delta_bytes,
        "disk_reads": disk_reads,
        "memory_before": mem_before,
        "memory_after": mem_after,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_model_path_in_backend_command_line() {
        let cmd = b"llama-server\0-ngl\0999\0-m\0/models/a b.gguf\0--port\x008099\0";
        assert_eq!(
            model_path_from_cmdline(cmd).as_deref(),
            Some("/models/a b.gguf")
        );
        let cmd = b"llama-server\0--model=/m/x.gguf\0";
        assert_eq!(model_path_from_cmdline(cmd).as_deref(), Some("/m/x.gguf"));
        assert_eq!(
            model_path_from_cmdline(b"llama-server\0--port\x009\0"),
            None
        );
    }

    #[test]
    fn picks_longest_mount_and_reads_device_counter() {
        let mountinfo = "\
25 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw\n\
90 25 0:50 / /mnt/win/E rw,noatime shared:40 - fuseblk /dev/nvme0n1p2 rw,user_id=0\n\
91 25 0:51 / /mnt/win rw shared:41 - tmpfs tmpfs rw\n";
        assert_eq!(
            mount_source_for("/mnt/win/E/Models/x.gguf", mountinfo),
            Some(("/dev/nvme0n1p2".to_owned(), "fuseblk".to_owned()))
        );
        assert_eq!(
            mount_source_for("/home/u/x.gguf", mountinfo),
            Some(("/dev/sda2".to_owned(), "ext4".to_owned()))
        );
        // "/mnt/win/Extra" is not inside "/mnt/win/E"
        assert_eq!(
            mount_source_for("/mnt/win/Extra/x.gguf", mountinfo).map(|m| m.1),
            Some("tmpfs".to_owned())
        );
        let diskstats = " 259 0 nvme0n1 100 2 2000 5 0 0 0 0 0 0 0\n 259 2 nvme0n1p2 90 2 1000 5 0 0 0 0 0 0 0\n";
        assert_eq!(diskstats_read_bytes(diskstats, "nvme0n1p2"), Some(512_000));
        assert_eq!(diskstats_read_bytes(diskstats, "nvme0n1"), Some(1_024_000));
        assert_eq!(diskstats_read_bytes(diskstats, "sdz"), None);
    }

    #[test]
    fn device_counter_wins_on_userspace_filesystems() {
        let before = json!({"io_read_bytes": 10, "model_device_read_bytes": 1000, "model_filesystem": "fuseblk", "model_device": "nvme0n1p2"});
        let after = json!({"io_read_bytes": 10, "model_device_read_bytes": 5000, "model_filesystem": "fuseblk", "model_device": "nvme0n1p2"});
        let d = disk_read_deltas(Some(&before), Some(&after));
        assert_eq!(d["process_read_bytes_delta"], 0);
        assert_eq!(d["model_device_read_bytes_delta"], 4000);
        assert_eq!(d["process_counter_reliable"], false);
        assert_eq!(d["best_read_bytes_delta"], 4000);

        let before = json!({"io_read_bytes": 10});
        let after = json!({"io_read_bytes": 70});
        let d = disk_read_deltas(Some(&before), Some(&after));
        assert_eq!(d["best_read_bytes_delta"], 60);
        assert_eq!(d["process_counter_reliable"], true);
        assert!(disk_read_deltas(None, None)["best_read_bytes_delta"].is_null());
    }

    #[test]
    fn validates_tool_call_json_with_or_without_fences() {
        assert!(validate_json_tool_call(
            r#"{"tool":"read_file","path":"src/lib.rs","start_line":1,"end_line":40}"#
        ));
        assert!(validate_json_tool_call(
            "```json\n{\"tool\":\"read_file\",\"path\":\"src/lib.rs\"}\n```"
        ));
        assert!(!validate_json_tool_call("not json"));
    }

    #[test]
    fn refuses_non_loopback_urls() {
        assert!(validate_loopback("http://127.0.0.1:8098").is_ok());
        assert!(validate_loopback("http://203.0.113.50:8098").is_err());
    }
}
