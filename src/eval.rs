//! Pure-Rust inference evaluation harness: coding, JSON tool-call, general reasoning,
//! concurrent batched prompts, and OS memory / SSD read telemetry on loopback endpoints.
use anyhow::{bail, ensure, Context, Result};
use reqwest::{Client, Url};
use serde_json::{json, Value};
use std::{
    fs,
    time::{Duration, Instant},
};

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
    json!({
        "pid": pid,
        "rss_mib": parse_kib("VmRSS:"),
        "peak_rss_mib": parse_kib("VmHWM:"),
        "swap_mib": parse_kib("VmSwap:"),
        "io_rchar_bytes": parse_io("rchar:"),
        "io_read_bytes": parse_io("read_bytes:"),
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
    ensure!(status.is_success(), "completion failed with {status}: {text}");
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
        let mut res =
            send_completion(&client, &endpoint, &options.model, spec.prompt, options.max_tokens)
                .await?;
        let content = res["raw_content"].as_str().unwrap_or("").to_string();
        if let Some(obj) = res.as_object_mut() {
            obj.remove("raw_content");
            obj.insert("name".into(), json!(spec.name));
            if spec.expect_json {
                obj.insert("valid_json_tool_call".into(), json!(validate_json_tool_call(&content)));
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
        set.spawn(async move {
            send_completion(&client_c, &url_c, &model_c, prompt, max_t).await
        });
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

    let io_delta_bytes = match (
        proc_before.as_ref().and_then(|p| p["io_read_bytes"].as_u64()),
        proc_after.as_ref().and_then(|p| p["io_read_bytes"].as_u64()),
    ) {
        (Some(a), Some(b)) => Some(b.saturating_sub(a)),
        _ => None,
    };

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
        "memory_before": mem_before,
        "memory_after": mem_after,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(validate_loopback("http://192.168.1.50:8098").is_err());
    }
}
