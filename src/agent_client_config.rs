//! Pure-Rust coding-agent integration helper (`twarok connect`, inspired by Strata):
//! prints/writes clean client snippets for Claude Code, Codex CLI, OpenCode, and Zed
//! pointing at Twarok's local endpoint, and `--check` verifies chat + JSON tool calls live.
use anyhow::{bail, ensure, Context, Result};
use reqwest::{Client, Url};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClientApp {
    ClaudeCode,
    Codex,
    OpenCode,
    Zed,
    All,
}

impl ClientApp {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "claude" | "claude-code" | "claudecode" => Ok(Self::ClaudeCode),
            "codex" | "codex-cli" => Ok(Self::Codex),
            "opencode" | "open-code" => Ok(Self::OpenCode),
            "zed" => Ok(Self::Zed),
            "all" => Ok(Self::All),
            _ => bail!("unknown target '{raw}' (expected: claude-code, codex, opencode, zed, all)"),
        }
    }
}

fn validate_local_url(raw: &str) -> Result<Url> {
    let url = Url::parse(raw).context("invalid endpoint URL")?;
    ensure!(
        url.scheme() == "http",
        "endpoint URL must start with http://"
    );
    ensure!(
        matches!(
            url.host_str(),
            Some("127.0.0.1" | "::1" | "[::1]" | "localhost")
        ),
        "twarok connect targets loopback local servers only"
    );
    Ok(url)
}

pub fn render_snippets(app: ClientApp, url: &str, model: &str) -> Result<Value> {
    let parsed = validate_local_url(url)?;
    let root = format!(
        "{}://{}{}",
        parsed.scheme(),
        parsed.host_str().unwrap_or("127.0.0.1"),
        parsed.port().map(|p| format!(":{p}")).unwrap_or_default()
    );
    let openai_v1 = format!("{root}/v1");

    let claude = json!({
        "env": {
            "ANTHROPIC_BASE_URL": root,
            "ANTHROPIC_AUTH_TOKEN": "twarok-local",
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_SMALL_FAST_MODEL": model,
        },
        "shell": format!("export ANTHROPIC_BASE_URL=\"{root}\" ANTHROPIC_AUTH_TOKEN=\"twarok-local\" ANTHROPIC_MODEL=\"{model}\"\nclaude"),
    });
    let codex = json!({
        "config_toml": format!(
            "model = \"{model}\"\nmodel_provider = \"twarok\"\n\n[model_providers.twarok]\nname = \"Twarok Local\"\nbase_url = \"{openai_v1}\"\nwire_api = \"responses\"\n"
        ),
    });
    let opencode = json!({
        "provider": {
            "twarok": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Twarok Local",
                "options": { "baseURL": openai_v1 },
                "models": {
                    (model): { "name": model }
                }
            }
        }
    });
    let zed = json!({
        "language_models": {
            "openai_compatible": {
                "Twarok": {
                    "api_url": openai_v1,
                    "available_models": [{ "name": model, "max_tokens": 32768, "capabilities": { "tools": true } }]
                }
            }
        }
    });

    Ok(match app {
        ClientApp::ClaudeCode => {
            json!({ "app": "claude-code", "url": root, "model": model, "config": claude })
        }
        ClientApp::Codex => {
            json!({ "app": "codex", "url": openai_v1, "model": model, "config": codex })
        }
        ClientApp::OpenCode => {
            json!({ "app": "opencode", "url": openai_v1, "model": model, "config": opencode })
        }
        ClientApp::Zed => json!({ "app": "zed", "url": openai_v1, "model": model, "config": zed }),
        ClientApp::All => json!({
            "openai_base_url": openai_v1,
            "anthropic_base_url": root,
            "model": model,
            "clients": {
                "claude_code": claude,
                "codex": codex,
                "opencode": opencode,
                "zed": zed,
            }
        }),
    })
}

pub async fn verify_live_endpoint(url: &str, model: &str, timeout_seconds: u64) -> Result<Value> {
    let base = validate_local_url(url)?;
    let chat_url = base
        .join("/v1/chat/completions")
        .context("building /v1/chat/completions URL")?;
    let client = Client::builder()
        .timeout(Duration::from_secs(timeout_seconds.max(10)))
        .build()?;

    let t0 = Instant::now();
    let probe_body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "Say ok."}],
        "max_tokens": 16,
        "temperature": 0.0,
    });
    let resp = client
        .post(chat_url.clone())
        .json(&probe_body)
        .send()
        .await?;
    ensure!(
        resp.status().is_success(),
        "chat check failed with {}",
        resp.status()
    );
    let chat_json: Value = resp.json().await?;
    let chat_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let tool_body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "Read src/lib.rs lines 1 to 10 using the read_file tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a line range from a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer" }
                    },
                    "required": ["path"]
                }
            }
        }],
        "tool_choice": "auto",
        "max_tokens": 96,
        "temperature": 0.0
    });
    let resp2 = client.post(chat_url).json(&tool_body).send().await?;
    ensure!(
        resp2.status().is_success(),
        "tool-call check failed with {}",
        resp2.status()
    );
    let tool_json: Value = resp2.json().await?;
    let tool_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let tool_calls = tool_json["choices"][0]["message"]["tool_calls"].as_array();
    let tool_ok = tool_calls.is_some_and(|arr| {
        arr.iter()
            .any(|call| call["function"]["name"].as_str() == Some("read_file"))
    });

    Ok(json!({
        "schema": "twarok.connect_check.v1",
        "chat_ok": chat_json["choices"][0]["message"]["content"].is_string(),
        "chat_wall_ms": chat_ms,
        "tool_call_ok": tool_ok,
        "tool_call_wall_ms": tool_ms,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_all_client_configs_for_loopback_endpoints() {
        let out = render_snippets(ClientApp::All, "http://127.0.0.1:8098", "ornith-122b").unwrap();
        assert_eq!(out["openai_base_url"], "http://127.0.0.1:8098/v1");
        assert_eq!(out["anthropic_base_url"], "http://127.0.0.1:8098");
        assert!(out["clients"]["claude_code"]["shell"]
            .as_str()
            .unwrap()
            .contains("127.0.0.1:8098"));
        assert!(out["clients"]["codex"]["config_toml"]
            .as_str()
            .unwrap()
            .contains("wire_api = \"responses\""));
    }

    #[test]
    fn refuses_remote_urls() {
        assert!(render_snippets(ClientApp::Codex, "http://10.0.0.5:8098", "m").is_err());
    }
}
