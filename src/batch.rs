//! Pure-Rust cold-expert batch coalescer (`twarok batch`, inspired by AirLLM / Evan Ovadia
//! throughput batching): drives N bounded concurrent slots against the loopback endpoint so
//! cold SSD/RAM expert loads amortize across multiple prompts instead of stalling per request.
use anyhow::{bail, ensure, Context, Result};
use reqwest::{Client, Url};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

#[derive(Clone, Debug)]
pub struct BatchOptions {
    pub url: String,
    pub model: String,
    pub input: std::path::PathBuf,
    pub output: std::path::PathBuf,
    pub concurrency: usize,
    pub max_tokens: u16,
    pub timeout_seconds: u64,
    pub pid: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct BatchPrompt {
    pub id: String,
    pub prompt: String,
}

fn validate_loopback(raw: &str) -> Result<Url> {
    let url = Url::parse(raw).context("invalid endpoint URL")?;
    ensure!(url.scheme() == "http", "endpoint must use local HTTP");
    ensure!(
        matches!(url.host_str(), Some("127.0.0.1" | "::1" | "[::1]")),
        "twarok batch targets loopback URLs only"
    );
    Ok(url)
}

pub fn load_prompts_jsonl(path: &Path) -> Result<Vec<BatchPrompt>> {
    let file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut prompts = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSON on line {}", idx + 1))?;
        let prompt = item["prompt"]
            .as_str()
            .or_else(|| item["content"].as_str())
            .context("JSONL row missing 'prompt' or 'content' string")?
            .to_string();
        let id = item["id"]
            .as_str()
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("row-{}", idx + 1));
        prompts.push(BatchPrompt { id, prompt });
    }
    ensure!(
        !prompts.is_empty(),
        "batch input JSONL contained no prompts"
    );
    Ok(prompts)
}

pub async fn run(options: BatchOptions) -> Result<Value> {
    let base = validate_loopback(&options.url)?;
    let endpoint = base
        .join("/v1/chat/completions")
        .context("building /v1/chat/completions URL")?;
    ensure!(
        (1..=32).contains(&options.concurrency),
        "concurrency must be 1..32"
    );
    ensure!(
        (10..=3600).contains(&options.timeout_seconds),
        "timeout must be 10..3600 seconds"
    );

    let prompts = load_prompts_jsonl(&options.input)?;
    let client = Client::builder()
        .timeout(Duration::from_secs(options.timeout_seconds))
        .build()?;
    let sem = Arc::new(Semaphore::new(options.concurrency));

    let proc_before = options.pid.map(crate::model_evaluation::read_proc_stats);
    let started = Instant::now();

    let mut set = tokio::task::JoinSet::new();
    for (seq, item) in prompts.into_iter().enumerate() {
        let permit = sem.clone().acquire_owned().await?;
        let client_c = client.clone();
        let url_c = endpoint.clone();
        let model_c = options.model.clone();
        let max_tokens = options.max_tokens;
        set.spawn(async move {
            let _permit = permit;
            let t0 = Instant::now();
            let body = json!({
                "model": model_c,
                "messages": [{"role": "user", "content": item.prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": false,
            });
            let resp = client_c.post(url_c).json(&body).send().await?;
            let status = resp.status();
            let text = resp.text().await?;
            ensure!(
                status.is_success(),
                "batch item {} failed {status}: {text}",
                item.id
            );
            let parsed: Value = serde_json::from_str(&text)?;
            let timings = &parsed["timings"];
            let prompt_tokens = timings["prompt_n"]
                .as_u64()
                .or_else(|| parsed["usage"]["prompt_tokens"].as_u64())
                .unwrap_or(0);
            let completion_tokens = timings["predicted_n"]
                .as_u64()
                .or_else(|| parsed["usage"]["completion_tokens"].as_u64())
                .unwrap_or(0);
            let content = parsed["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string();
            Ok::<(usize, Value), anyhow::Error>((
                seq,
                json!({
                    "id": item.id,
                    "wall_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "prompt_per_second": timings["prompt_per_second"],
                    "predicted_per_second": timings["predicted_per_second"],
                    "response": content,
                }),
            ))
        });
    }

    let mut results = Vec::new();
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok(pair)) => results.push(pair),
            Ok(Err(e)) => bail!("{e:#}"),
            Err(e) => bail!("batch join error: {e}"),
        }
    }
    results.sort_by_key(|(seq, _)| *seq);

    let wall_s = started.elapsed().as_secs_f64();
    let proc_after = options.pid.map(crate::model_evaluation::read_proc_stats);
    let disk_reads =
        crate::model_evaluation::disk_read_deltas(proc_before.as_ref(), proc_after.as_ref());
    let io_delta_bytes = disk_reads["best_read_bytes_delta"].as_u64();

    let tmp_path = options.output.with_extension("jsonl.tmp");
    let mut out =
        fs::File::create(&tmp_path).with_context(|| format!("creating {}", tmp_path.display()))?;
    let mut total_prompt = 0_u64;
    let mut total_completion = 0_u64;
    for (_, row) in &results {
        total_prompt += row["prompt_tokens"].as_u64().unwrap_or(0);
        total_completion += row["completion_tokens"].as_u64().unwrap_or(0);
        writeln!(out, "{}", serde_json::to_string(row)?)?;
    }
    out.flush()?;
    fs::rename(&tmp_path, &options.output)?;

    let count = results.len() as f64;
    Ok(json!({
        "schema": "twarok.batch.v1",
        "concurrency": options.concurrency,
        "prompts_completed": results.len(),
        "wall_seconds": wall_s,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "aggregate_decode_tok_s": if wall_s > 0.0 { total_completion as f64 / wall_s } else { 0.0 },
        "physical_disk_read_bytes_delta": io_delta_bytes,
        "disk_reads": disk_reads,
        "read_bytes_per_prompt": io_delta_bytes.map(|b| b as f64 / count.max(1.0)),
        "output_jsonl": options.output.display().to_string(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_jsonl_prompts_and_rejects_remote_url() {
        let dir = std::env::temp_dir().join(format!("twarok-batch-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("in.jsonl");
        fs::write(
            &file,
            "{\"id\":\"a\",\"prompt\":\"hello\"}\n{\"content\":\"world\"}\n",
        )
        .unwrap();
        let items = load_prompts_jsonl(&file).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].id, "a");
        assert_eq!(items[1].id, "row-2");
        assert!(validate_loopback("http://203.0.113.2:8098").is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
