use anyhow::{bail, ensure, Context, Result};
use reqwest::{Client, Url};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

const MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
const PROMPT: &str = "Reply with only the integer obtained by adding two and two.";
const LONG_DECODE_PROMPT: &str = "Write a detailed, numbered explanation of how a computer loads a model and generates tokens. Cover memory layout, CPU/GPU transfers, prompt processing, decoding, caching, and measurements. Include at least twenty numbered steps, each with two full sentences. Do not abbreviate your answer or stop after a summary.";
const MIN_VISIBLE_CHARS: usize = 256;

/// Keep arithmetic correctness and longer performance measurements distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum BenchWorkload {
    Arithmetic,
    LongDecode,
}

fn long_decode_qualifies(sample: &Sample, minimum: u16) -> bool {
    sample.tokens.is_some_and(|t| t >= u64::from(minimum))
        && sample.content.chars().count() >= MIN_VISIBLE_CHARS
}

/// Long generation needs both visible output and backend token accounting.
/// This is a measurement-duration gate, not a semantic-quality certificate.
pub fn enforce_long_decode(receipt: &Value) -> Result<()> {
    ensure!(
        receipt["workload"] == "long-decode"
            && receipt["long_decode"]["all_samples_qualify"] == true,
        "long-decode acceptance failed: at least one sample lacked enough visible text or reported completion tokens"
    );
    Ok(())
}

impl BenchWorkload {
    fn name(self) -> &'static str {
        match self {
            Self::Arithmetic => "arithmetic",
            Self::LongDecode => "long-decode",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub direct: String,
    pub gateway: String,
    pub model: String,
    pub runs: u8,
    pub warmups: u8,
    pub max_tokens: u16,
    pub streaming: bool,
    pub generation_seconds: u16,
    /// Optional model-specific chat-template control; never applied implicitly.
    pub reasoning_strength: Option<String>,
    pub workload: BenchWorkload,
    /// Minimum backend-reported completion tokens for each long-decode sample.
    pub min_completion_tokens: u16,
}

/// A transport match does not imply the underlying model is correct.
/// A strict receipt must contain both matched output and the expected fixture answer.
pub fn enforce_correctness(receipt: &Value) -> Result<()> {
    ensure!(
        receipt["workload"] == "arithmetic",
        "arithmetic correctness gate is not valid for long-decode workload"
    );
    ensure!(
        receipt["all_output_pairs_match"] == true,
        "strict acceptance failed: direct and gateway output parity not verified"
    );
    ensure!(
        receipt["arithmetic_fixture"]["all_correct"] == true,
        "strict acceptance failed: matching outputs did not satisfy arithmetic correctness (exact answer required)"
    );
    Ok(())
}

#[derive(Debug, Clone)]
struct Sample {
    content: String,
    elapsed_ms: f64,
    ttft_ms: Option<f64>,
    tokens: Option<u64>,
    native_timing: Value,
}

#[derive(Default)]
struct StreamState {
    buffer: Vec<u8>,
    text: String,
    done: bool,
    tokens: Option<u64>,
    first_token_ms: Option<f64>,
    native_timing: Value,
}

fn loopback_url(raw: &str) -> Result<Url> {
    let url = Url::parse(raw).context("invalid endpoint URL")?;
    ensure!(url.scheme() == "http", "endpoint must use local HTTP");
    ensure!(
        matches!(url.host_str(), Some("127.0.0.1" | "::1" | "[::1]")),
        "endpoint must be numeric loopback"
    );
    ensure!(
        url.port().is_some()
            && url.path() == "/"
            && url.query().is_none()
            && url.fragment().is_none()
            && url.username().is_empty()
            && url.password().is_none(),
        "endpoint must include a port and no credentials, path or query"
    );
    Ok(url)
}

impl BenchOptions {
    fn validate(&self) -> Result<(Url, Url)> {
        ensure!((1..=20).contains(&self.runs), "runs must be 1..20");
        ensure!(self.warmups <= 3, "warmups must be 0..3");
        ensure!(
            (5..=300).contains(&self.generation_seconds),
            "generation timeout must be 5..300 seconds"
        );
        ensure!(
            (1..=2048).contains(&self.max_tokens),
            "max_tokens must be 1..2048"
        );
        if self.workload == BenchWorkload::LongDecode {
            ensure!(
                self.streaming,
                "long-decode measurement requires streaming for first-token timing"
            );
            ensure!(
                self.min_completion_tokens >= 64 && self.min_completion_tokens <= self.max_tokens,
                "min completion tokens must be 64..max_tokens for long-decode"
            );
        }
        if let Some(level) = &self.reasoning_strength {
            ensure!(
                matches!(level.as_str(), "low" | "medium" | "high" | "xhigh"),
                "reasoning strength must be low, medium, high or xhigh"
            );
        }
        ensure!(
            !self.model.trim().is_empty() && self.model.len() <= 256,
            "invalid model ID"
        );
        let direct = loopback_url(&self.direct)?;
        let gateway = loopback_url(&self.gateway)?;
        ensure!(
            direct != gateway,
            "direct and gateway must be different endpoints"
        );
        Ok((direct, gateway))
    }
}

fn url_with_path(base: &Url, path: &str) -> Url {
    let mut result = base.clone();
    result.set_path(path);
    result
}

fn client(generation_seconds: u16) -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(u64::from(generation_seconds)))
        .build()?)
}

async fn bounded_body(mut response: reqwest::Response) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        ensure!(
            chunk.len() <= MAX_RESPONSE_BYTES.saturating_sub(data.len()),
            "backend response exceeds 2 MiB"
        );
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

async fn check_model(client: &Client, base: &Url, expected: &str) -> Result<()> {
    let response = client.get(url_with_path(base, "/v1/models")).send().await?;
    ensure!(response.status().is_success(), "model discovery HTTP error");
    let bytes = bounded_body(response).await?;
    let json: Value = serde_json::from_slice(&bytes).context("invalid model discovery JSON")?;
    let found = json["data"]
        .as_array()
        .context("missing model discovery list")?
        .iter()
        .any(|item| item["id"].as_str() == Some(expected));
    ensure!(found, "requested model not advertised by both endpoints");
    Ok(())
}

/// Native llama.cpp timings are optional; invalid values cannot become measurements.
fn timing_metric(timing: &Value, key: &str) -> Option<f64> {
    timing[key].as_f64().filter(|v| v.is_finite() && *v > 0.0)
}

fn native_timing(value: &Value) -> Value {
    let timings = &value["timings"];
    if !timings.is_object() {
        return Value::Null;
    }
    let prefill = timing_metric(timings, "prompt_ms");
    let decode = timing_metric(timings, "predicted_ms");
    let prefill_rate = timing_metric(timings, "prompt_per_second");
    let decode_rate = timing_metric(timings, "predicted_per_second");
    if prefill.is_none() && decode.is_none() && prefill_rate.is_none() && decode_rate.is_none() {
        return Value::Null;
    }
    json!({
        "prefill_ms": prefill,
        "decode_ms": decode,
        "prefill_tokens_per_second": prefill_rate,
        "decode_tokens_per_second": decode_rate
    })
}

fn native_summary(samples: &[Sample]) -> Value {
    let metric = |name: &str| {
        samples
            .iter()
            .filter_map(|s| s.native_timing[name].as_f64())
            .collect::<Vec<f64>>()
    };
    json!({
        "samples_with_native_timing": samples.iter().filter(|s| !s.native_timing.is_null()).count(),
        "prefill_ms_p50": percentile(metric("prefill_ms"), 0.50),
        "decode_ms_p50": percentile(metric("decode_ms"), 0.50),
        "prefill_tokens_per_second_p50": percentile(metric("prefill_tokens_per_second"), 0.50),
        "decode_tokens_per_second_p50": percentile(metric("decode_tokens_per_second"), 0.50)
    })
}

impl StreamState {
    fn feed(&mut self, bytes: &[u8], started: Instant) -> Result<()> {
        ensure!(
            bytes.len() <= MAX_RESPONSE_BYTES.saturating_sub(self.buffer.len()),
            "SSE event exceeds limit"
        );
        self.buffer.extend_from_slice(bytes);
        loop {
            let lf = self
                .buffer
                .windows(2)
                .position(|part| part == b"\n\n")
                .map(|pos| (pos, 2));
            let crlf = self
                .buffer
                .windows(4)
                .position(|part| part == b"\r\n\r\n")
                .map(|pos| (pos, 4));
            let delimiter = match (lf, crlf) {
                (Some(left), Some(right)) => Some(if left.0 < right.0 { left } else { right }),
                (Some(value), None) | (None, Some(value)) => Some(value),
                (None, None) => None,
            };
            let Some((end, separator_len)) = delimiter else {
                break;
            };
            let event: Vec<u8> = self.buffer.drain(..end + separator_len).collect();
            let line = String::from_utf8(event).context("invalid SSE UTF-8")?;
            for row in line.lines() {
                if let Some(data) = row.strip_prefix("data:") {
                    self.event(data.trim(), started)?;
                }
            }
        }
        Ok(())
    }

    fn event(&mut self, data: &str, started: Instant) -> Result<()> {
        if self.done {
            bail!("SSE data received after terminal marker");
        }
        if data == "[DONE]" {
            self.done = true;
            return Ok(());
        }
        let value: Value = serde_json::from_str(data).context("invalid SSE JSON")?;
        if let Some(error) = value.get("error") {
            bail!("upstream reported SSE error: {}", error.is_object());
        }
        if let Some(content) = value["choices"][0]["delta"]["content"].as_str() {
            ensure!(
                content.len() <= MAX_RESPONSE_BYTES.saturating_sub(self.text.len()),
                "SSE completion exceeds limit"
            );
            if !content.is_empty() && self.first_token_ms.is_none() {
                self.first_token_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            self.text.push_str(content);
        }
        if let Some(count) = value["usage"]["completion_tokens"].as_u64() {
            self.tokens = Some(count);
        }
        let timings = native_timing(&value);
        if !timings.is_null() {
            self.native_timing = timings;
        }
        Ok(())
    }
}

fn completion_payload(opt: &BenchOptions) -> Value {
    let mut payload = json!({
        "model": opt.model,
        "messages": [{"role": "user", "content": match opt.workload {
            BenchWorkload::Arithmetic => PROMPT,
            BenchWorkload::LongDecode => LONG_DECODE_PROMPT,
        }}],
        "temperature": 0,
        "seed": 1,
        "max_tokens": opt.max_tokens,
        "stream": opt.streaming,
        "stream_options": { "include_usage": true }
    });
    if let Some(strength) = &opt.reasoning_strength {
        payload["chat_template_kwargs"] = json!({"reasoning_strength": strength});
    }
    payload
}

async fn complete(client: &Client, base: &Url, opt: &BenchOptions) -> Result<Sample> {
    let started = Instant::now();
    let response = client
        .post(url_with_path(base, "/v1/chat/completions"))
        .json(&completion_payload(opt))
        .send()
        .await?;
    ensure!(response.status().is_success(), "completion HTTP error");
    if opt.streaming {
        let mut response = response;
        let mut parsed = StreamState::default();
        let mut received = 0usize;
        while let Some(chunk) = response.chunk().await? {
            ensure!(
                chunk.len() <= MAX_RESPONSE_BYTES.saturating_sub(received),
                "streaming response exceeds 2 MiB"
            );
            received += chunk.len();
            parsed.feed(&chunk, started)?;
        }
        ensure!(parsed.done, "SSE stream ended without [DONE]");
        ensure!(
            parsed.buffer.iter().all(u8::is_ascii_whitespace),
            "SSE stream ended with partial event"
        );
        ensure!(!parsed.text.is_empty(), "backend generated no text");
        Ok(Sample {
            content: parsed.text,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            ttft_ms: parsed.first_token_ms,
            tokens: parsed.tokens,
            native_timing: parsed.native_timing,
        })
    } else {
        let bytes = bounded_body(response).await?;
        let json: Value = serde_json::from_slice(&bytes).context("invalid completion JSON")?;
        let content = json["choices"][0]["message"]["content"]
            .as_str()
            .context("completion response missing message content")?;
        ensure!(!content.is_empty(), "backend generated no text");
        Ok(Sample {
            content: content.to_owned(),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            ttft_ms: None,
            tokens: json["usage"]["completion_tokens"].as_u64(),
            native_timing: native_timing(&json),
        })
    }
}

fn percentile(mut values: Vec<f64>, pct: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let index = ((values.len() as f64 * pct).ceil() as usize).saturating_sub(1);
    values.get(index).copied()
}

fn summary(samples: &[Sample]) -> Value {
    let elapsed: Vec<f64> = samples.iter().map(|s| s.elapsed_ms).collect();
    let ttft: Vec<f64> = samples.iter().filter_map(|s| s.ttft_ms).collect();
    json!({
        "latency_ms_p50": percentile(elapsed.clone(), 0.50),
        "latency_ms_p95": percentile(elapsed, 0.95),
        "ttft_ms_p50": percentile(ttft.clone(), 0.50),
        "ttft_ms_p95": percentile(ttft, 0.95),
        "completion_tokens": samples.iter().map(|s| s.tokens).collect::<Vec<_>>(),
        "native_timing": native_summary(samples),
    })
}

/// Performs actual completions against two already-running local services.
/// Never starts, shuts down, discovers or attaches to other processes.
pub async fn bench(options: BenchOptions) -> Result<Value> {
    bench_inner(options, false).await
}

// Only the owned tuning path consumes the digest of fixed, built-in prompts.
// Ordinary acceptance receipts continue omitting model outputs and digests.
pub(crate) async fn bench_for_tuning(options: BenchOptions) -> Result<Value> {
    bench_inner(options, true).await
}

async fn bench_inner(options: BenchOptions, tuning: bool) -> Result<Value> {
    let (direct, gateway) = options.validate()?;
    let client = client(options.generation_seconds)?;
    check_model(&client, &direct, &options.model).await?;
    check_model(&client, &gateway, &options.model).await?;

    for _ in 0..options.warmups {
        let _ = complete(&client, &direct, &options).await?;
        let _ = complete(&client, &gateway, &options).await?;
    }

    let mut direct_samples = Vec::new();
    let mut gateway_samples = Vec::new();
    let mut matches = 0usize;
    let mut direct_correct = 0usize;
    let mut gateway_correct = 0usize;
    for index in 0..options.runs {
        // Alternate order to reduce systematic first/second-request bias.
        let (a, b) = if index % 2 == 0 {
            (
                complete(&client, &direct, &options).await?,
                complete(&client, &gateway, &options).await?,
            )
        } else {
            let via = complete(&client, &gateway, &options).await?;
            let native = complete(&client, &direct, &options).await?;
            (native, via)
        };
        if a.content == b.content {
            matches += 1;
        }
        // Identical transport output is not proof the model answered correctly.
        // This verifies only the single exact-answer arithmetic fixture above.
        if a.content.trim() == "4" {
            direct_correct += 1;
        }
        if b.content.trim() == "4" {
            gateway_correct += 1;
        }
        direct_samples.push(a);
        gateway_samples.push(b);
    }
    let direct_med = percentile(direct_samples.iter().map(|s| s.elapsed_ms).collect(), 0.5)
        .context("no direct samples")?;
    let gateway_med = percentile(gateway_samples.iter().map(|s| s.elapsed_ms).collect(), 0.5)
        .context("no gateway samples")?;
    let arithmetic = if options.workload == BenchWorkload::Arithmetic {
        json!({
            "expected": "4",
            "direct_exact_matches": direct_correct,
            "gateway_exact_matches": gateway_correct,
            "all_correct": direct_correct == options.runs as usize && gateway_correct == options.runs as usize,
            "note": "One exact-answer arithmetic sanity check; not a general reasoning or model-quality benchmark."
        })
    } else {
        Value::Null
    };
    let long_decode = if options.workload == BenchWorkload::LongDecode {
        let direct_valid = direct_samples
            .iter()
            .filter(|s| long_decode_qualifies(s, options.min_completion_tokens))
            .count();
        let gateway_valid = gateway_samples
            .iter()
            .filter(|s| long_decode_qualifies(s, options.min_completion_tokens))
            .count();
        json!({
            "minimum_backend_reported_completion_tokens": options.min_completion_tokens,
            "minimum_visible_chars": MIN_VISIBLE_CHARS,
            "direct_qualifying_samples": direct_valid,
            "gateway_qualifying_samples": gateway_valid,
            "all_samples_qualify": direct_valid == options.runs as usize && gateway_valid == options.runs as usize,
            "note": "Depth gate requires backend-reported token usage AND substantial visible text for every run. Completion-token counts can include hidden reasoning. This does not assess semantic quality, correctness, expert caching, or physical GPU utilisation."
        })
    } else {
        Value::Null
    };

    let mut report = json!({
        "schema": "twarok.inference_acceptance.v1",
        "runs": options.runs,
        "warmups": options.warmups,
        "streaming": options.streaming,
        "max_tokens": options.max_tokens,
        "workload": options.workload.name(),
        "reasoning_strength": options.reasoning_strength.as_deref().unwrap_or("backend-default"),
        "generation_seconds": options.generation_seconds,
        "model_identity": "advertised-on-both-endpoints-not-attested",
        "matching_output_pairs": matches,
        "all_output_pairs_match": matches == options.runs as usize,
        "arithmetic_fixture": arithmetic,
        "long_decode": long_decode,
        "direct": summary(&direct_samples),
        "gateway": summary(&gateway_samples),
        "gateway_minus_direct_p50_ms": gateway_med - direct_med,
        "note": "Paired direct/gateway HTTP latency and optional native backend prefill/decode timings. Longer output is needed before comparing throughput; even with a depth PASS, native throughput is backend-reported, not proof of GPU execution. The two endpoints may share one engine and these data alone do not compare two different engines. Generated text, model ID, prompt and endpoints are omitted."
    });
    if tuning {
        let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
        for s in direct_samples.iter().chain(&gateway_samples) {
            digest.update(&(s.content.len() as u64).to_le_bytes());
            digest.update(s.content.as_bytes());
            digest.update(&s.tokens.unwrap_or(u64::MAX).to_le_bytes());
        }
        report["_tuning_output_digest"] = json!(digest
            .finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>());
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        routing::{get, post},
        Json, Router,
    };
    use tokio::{net::TcpListener, task::JoinHandle};

    async fn server_with_answer(answer: &'static str) -> (Url, JoinHandle<()>) {
        let router = Router::new()
            .route("/v1/models", get(|| async {
                Json(json!({"data":[{"id":"test-model"}]}))
            }))
            .route("/v1/chat/completions", post(move || async move {
                Json(json!({"choices":[{"message":{"content":answer}}],"usage":{"completion_tokens":1}}))
            }));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        (Url::parse(&format!("http://{addr}")).unwrap(), task)
    }

    async fn server() -> (Url, JoinHandle<()>) {
        server_with_answer("4").await
    }

    #[test]
    fn rejects_external_credentials_and_implicit_ports() {
        for invalid in [
            "http://example.com:8080",
            "http://127.0.0.1/v1",
            "http://127.0.0.1:80/",
            "http://u:p@127.0.0.1:1234/",
            "https://127.0.0.1:8080/",
            "http://127.0.0.1:8080/v1",
        ] {
            assert!(loopback_url(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn reasoning_control_is_opt_in_and_validated() {
        let mut opt = BenchOptions {
            direct: "http://127.0.0.1:8001".into(),
            gateway: "http://127.0.0.1:8002".into(),
            model: "test-model".into(),
            runs: 1,
            warmups: 0,
            max_tokens: 512,
            streaming: true,
            generation_seconds: 60,
            reasoning_strength: None,
            workload: BenchWorkload::Arithmetic,
            min_completion_tokens: 128,
        };
        opt.validate().unwrap();
        assert!(completion_payload(&opt)
            .get("chat_template_kwargs")
            .is_none());
        opt.reasoning_strength = Some("low".into());
        opt.validate().unwrap();
        assert_eq!(
            completion_payload(&opt)["chat_template_kwargs"]["reasoning_strength"],
            "low"
        );
        opt.reasoning_strength = Some("unsupported".into());
        assert!(opt.validate().is_err());
        opt.reasoning_strength = None;
        opt.max_tokens = 2049;
        assert!(opt.validate().is_err());
    }

    #[test]
    fn long_decode_requires_streaming_and_meaningful_token_budget() {
        let mut opt = BenchOptions {
            direct: "http://127.0.0.1:8001".into(),
            gateway: "http://127.0.0.1:8002".into(),
            model: "test-model".into(),
            runs: 3,
            warmups: 1,
            max_tokens: 512,
            streaming: true,
            generation_seconds: 90,
            reasoning_strength: None,
            workload: BenchWorkload::LongDecode,
            min_completion_tokens: 128,
        };
        opt.validate().unwrap();
        let text = completion_payload(&opt)["messages"][0]["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(text.contains("twenty numbered steps"));
        assert!(!text.contains(PROMPT));
        opt.streaming = false;
        assert!(opt.validate().is_err());
        opt.streaming = true;
        opt.max_tokens = 100;
        assert!(opt.validate().is_err());
        opt.max_tokens = 512;
        opt.min_completion_tokens = 12;
        assert!(opt.validate().is_err());
    }

    #[test]
    fn long_decode_gate_cannot_be_passed_by_hidden_reasoning_or_short_answers() {
        let mut sample = Sample {
            content: "4".into(),
            elapsed_ms: 100.0,
            ttft_ms: Some(20.0),
            tokens: Some(512),
            native_timing: Value::Null,
        };
        assert!(!long_decode_qualifies(&sample, 128));
        sample.content = "This is a longer visible model response. ".repeat(16);
        assert!(long_decode_qualifies(&sample, 128));
        sample.tokens = None;
        assert!(!long_decode_qualifies(&sample, 128));
        sample.tokens = Some(20);
        assert!(!long_decode_qualifies(&sample, 128));
        assert!(enforce_long_decode(
            &json!({"workload":"long-decode","long_decode":{"all_samples_qualify":false}})
        )
        .is_err());
        assert!(enforce_long_decode(
            &json!({"workload":"long-decode","long_decode":{"all_samples_qualify":true}})
        )
        .is_ok());
        assert!(enforce_correctness(&json!({"workload":"long-decode","arithmetic_fixture":{"all_correct":true},"all_output_pairs_match":true})).is_err());
    }

    #[tokio::test]
    async fn long_decode_stream_receipt_tracks_depth_without_leaking_output() {
        use axum::http::header;
        let response_text =
            "A model must account for memory, bandwidth, context and token generation. ".repeat(12);
        let event = json!({
            "choices": [{"delta": {"content": response_text}}],
            "usage": {"completion_tokens": 256}
        });
        let response_body = format!("data: {event}\n\ndata: [DONE]\n\n");
        let router = Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({"data":[{"id":"test-model"}]})) }),
            )
            .route(
                "/v1/chat/completions",
                post(move || {
                    let response_body = response_body.clone();
                    async move { ([(header::CONTENT_TYPE, "text/event-stream")], response_body) }
                }),
            );
        let first = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let second = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let direct = first.local_addr().unwrap();
        let gateway = second.local_addr().unwrap();
        let direct_router = router.clone();
        let a = tokio::spawn(async move { axum::serve(first, direct_router).await.unwrap() });
        let b = tokio::spawn(async move { axum::serve(second, router).await.unwrap() });
        let receipt = bench(BenchOptions {
            direct: format!("http://{direct}"),
            gateway: format!("http://{gateway}"),
            model: "test-model".into(),
            runs: 2,
            warmups: 0,
            max_tokens: 512,
            streaming: true,
            generation_seconds: 60,
            reasoning_strength: None,
            workload: BenchWorkload::LongDecode,
            min_completion_tokens: 128,
        })
        .await
        .unwrap();
        assert_eq!(receipt["long_decode"]["all_samples_qualify"], true);
        assert_eq!(receipt["long_decode"]["direct_qualifying_samples"], 2);
        assert!(receipt["arithmetic_fixture"].is_null());
        enforce_long_decode(&receipt).unwrap();
        assert!(enforce_correctness(&receipt).is_err());
        assert!(!receipt.to_string().contains("A model must account"));
        a.abort();
        b.abort();
    }

    #[test]
    fn parses_fragmented_sse_and_requires_terminal_event() {
        let started = Instant::now();
        let mut s = StreamState::default();
        s.feed(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"4\"",
            started,
        )
        .unwrap();
        assert_eq!(s.text, "");
        s.feed(b"}}]}\n\ndata: [DONE]\n\n", started).unwrap();
        assert_eq!(s.text, "4");
        assert!(s.done);
        assert!(s.first_token_ms.is_some());
        assert!(s.feed(b"data: [DONE]\n\n", started).is_err());
    }

    #[test]
    fn accepts_crlf_sse_frames() {
        let started = Instant::now();
        let mut state = StreamState::default();
        state
            .feed(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"4\"}}]}\r\n\r\n",
                started,
            )
            .unwrap();
        state.feed(b"data: [DONE]\r\n\r\n", started).unwrap();
        assert_eq!(state.text, "4");
        assert!(state.done);
    }

    #[test]
    fn native_timings_are_optional_and_bounded_to_known_numeric_fields() {
        assert!(native_timing(&json!({})).is_null());
        assert!(native_timing(
            &json!({"timings":{"prompt_ms": -1, "predicted_per_second": "fast"}})
        )
        .is_null());
        let timing = native_timing(&json!({"timings":{
            "prompt_ms": 24.0, "predicted_ms": 125.0,
            "prompt_per_second": 500.0, "predicted_per_second": 48.0,
            "unexpected_private_field": "secret"
        }}));
        assert_eq!(timing["prefill_ms"], 24.0);
        assert_eq!(timing["decode_tokens_per_second"], 48.0);
        assert!(!timing.to_string().contains("secret"));
    }

    #[test]
    fn native_timing_streams_are_optional() {
        let started = Instant::now();
        let mut state = StreamState::default();
        let frame = concat!(
            r#"data: {"choices":[{"delta":{"content":"4"}}],"timings":{"prompt_per_second":12.0}}"#,
            "\n\n"
        );
        state.feed(frame.as_bytes(), started).unwrap();
        assert_eq!(state.native_timing["prefill_tokens_per_second"], 12.0);
    }

    #[tokio::test]
    async fn compares_streaming_through_real_proxy_router() {
        use async_stream::stream;
        use axum::{
            body::{Body, Bytes},
            http::header,
        };
        let backend = Router::new()
            .route("/v1/models", get(|| async {
                Json(json!({"data":[{"id":"test-model"}]}))
            }))
            .route("/v1/chat/completions", post(|| async {
                let frames = stream! {
                    yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"4\"}}]}\n\n"));
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
                };
                ([(header::CONTENT_TYPE, "text/event-stream")], Body::from_stream(frames))
            }));
        let native_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let native = native_listener.local_addr().unwrap();
        let native_task = tokio::spawn(async move {
            axum::serve(native_listener, backend).await.unwrap();
        });
        let gateway_config = crate::config::Config::new(
            "127.0.0.1:8098".parse().unwrap(),
            &format!("http://{native}"),
        )
        .unwrap();
        let router = crate::proxy::router(&gateway_config).unwrap();
        let gateway_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gateway_addr = gateway_listener.local_addr().unwrap();
        let gateway_task = tokio::spawn(async move {
            axum::serve(gateway_listener, router).await.unwrap();
        });
        let report = bench(BenchOptions {
            direct: format!("http://{native}"),
            gateway: format!("http://{gateway_addr}"),
            model: "test-model".into(),
            runs: 1,
            warmups: 0,
            max_tokens: 8,
            streaming: true,
            generation_seconds: 60,
            reasoning_strength: None,
            workload: BenchWorkload::Arithmetic,
            min_completion_tokens: 128,
        })
        .await
        .unwrap();
        assert_eq!(report["matching_output_pairs"], 1);
        assert_eq!(report["arithmetic_fixture"]["all_correct"], true);
        enforce_correctness(&report).unwrap();
        assert_eq!(report["streaming"], true);
        assert!(report["direct"]["ttft_ms_p50"].as_f64().is_some());
        assert!(report["gateway"]["ttft_ms_p50"].as_f64().is_some());
        native_task.abort();
        gateway_task.abort();
    }

    #[test]
    fn statistics_use_explicit_small_sample_nearest_rank() {
        assert_eq!(percentile(vec![5.0, 1.0, 3.0], 0.50), Some(3.0));
        assert_eq!(percentile(vec![5.0, 1.0, 3.0], 0.95), Some(5.0));
        assert_eq!(percentile(Vec::new(), 0.95), None);
    }

    #[tokio::test]
    async fn compares_live_local_http_without_disclosing_generated_text() {
        let (direct, d) = server().await;
        let (gateway, g) = server().await;
        let report = bench(BenchOptions {
            direct: direct.to_string(),
            gateway: gateway.to_string(),
            model: "test-model".into(),
            runs: 2,
            warmups: 1,
            max_tokens: 8,
            streaming: false,
            generation_seconds: 60,
            reasoning_strength: None,
            workload: BenchWorkload::Arithmetic,
            min_completion_tokens: 128,
        })
        .await
        .unwrap();
        assert_eq!(report["matching_output_pairs"], 2);
        assert_eq!(report["all_output_pairs_match"], true);
        assert_eq!(
            report["model_identity"],
            "advertised-on-both-endpoints-not-attested"
        );
        assert_eq!(report["arithmetic_fixture"]["direct_exact_matches"], 2);
        enforce_correctness(&report).unwrap();
        let text = report.to_string();
        assert!(!text.contains("test-model"));
        assert!(!text.contains("127.0.0.1"));
        d.abort();
        g.abort();
    }

    #[tokio::test]
    async fn matching_wrong_answers_fail_strict_acceptance() {
        let (direct, d) = server_with_answer("5").await;
        let (gateway, g) = server_with_answer("5").await;
        let report = bench(BenchOptions {
            direct: direct.to_string(),
            gateway: gateway.to_string(),
            model: "test-model".into(),
            runs: 2,
            warmups: 0,
            max_tokens: 8,
            streaming: false,
            generation_seconds: 60,
            reasoning_strength: None,
            workload: BenchWorkload::Arithmetic,
            min_completion_tokens: 128,
        })
        .await
        .unwrap();
        assert_eq!(report["all_output_pairs_match"], true);
        assert_eq!(report["arithmetic_fixture"]["all_correct"], false);
        assert_eq!(report["arithmetic_fixture"]["direct_exact_matches"], 0);
        assert!(enforce_correctness(&report)
            .unwrap_err()
            .to_string()
            .contains("matching outputs did not satisfy"));
        d.abort();
        g.abort();
    }

    #[tokio::test]
    async fn differing_answers_fail_strict_acceptance_even_when_one_is_correct() {
        let (direct, d) = server_with_answer("4").await;
        let (gateway, g) = server_with_answer("5").await;
        let report = bench(BenchOptions {
            direct: direct.to_string(),
            gateway: gateway.to_string(),
            model: "test-model".into(),
            runs: 1,
            warmups: 0,
            max_tokens: 8,
            streaming: false,
            generation_seconds: 60,
            reasoning_strength: None,
            workload: BenchWorkload::Arithmetic,
            min_completion_tokens: 128,
        })
        .await
        .unwrap();
        assert_eq!(report["all_output_pairs_match"], false);
        assert_eq!(report["arithmetic_fixture"]["direct_exact_matches"], 1);
        assert!(enforce_correctness(&report)
            .unwrap_err()
            .to_string()
            .contains("output parity not verified"));
        d.abort();
        g.abort();
    }

    #[tokio::test]
    async fn refuses_nonmatching_model_without_completions() {
        let (direct, d) = server().await;
        let (gateway, g) = server().await;
        let result = bench(BenchOptions {
            direct: direct.to_string(),
            gateway: gateway.to_string(),
            model: "wrong-model".into(),
            runs: 1,
            warmups: 0,
            max_tokens: 8,
            streaming: false,
            generation_seconds: 60,
            reasoning_strength: None,
            workload: BenchWorkload::Arithmetic,
            min_completion_tokens: 128,
        })
        .await;
        assert!(result.is_err());
        d.abort();
        g.abort();
    }
}
