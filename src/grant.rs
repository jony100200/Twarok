use anyhow::{ensure, Context, Result};
use reqwest::Url;
use serde_json::Value;
use std::{
    fs,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

const MAX_GRANT_BYTES: u64 = 8192;
const MAX_GRANT_LIFETIME_MS: u64 = 60 * 60 * 1000;
pub const SCHEMA: &str = "twarok.execution_grant.v1";

/// A trusted controller's locally installed, expiring routing instruction.
/// This does not independently attest model weights, process identity or a GPU lease.
#[derive(Clone, Debug)]
pub struct ExecutionGrant {
    pub node_id: String,
    pub model_id: String,
    pub model_sha256: String,
    pub engine_sha256: String,
    pub lease_id: String,
    pub expires_unix_ms: u64,
    pub max_in_flight: usize,
}

fn required_text<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("missing or invalid {key}"))
}

fn required_u64(value: &Value, key: &str) -> Result<u64> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing or invalid {key}"))
}

fn safe_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c))
}

fn hex_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|c| c.is_ascii_hexdigit())
}

pub fn now_unix_ms() -> Result<u64> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock before Unix epoch")?;
    Ok(u64::try_from(elapsed.as_millis()).context("invalid system clock")?)
}

impl ExecutionGrant {
    pub fn load(path: &Path, upstream: &Url) -> Result<Self> {
        let metadata = fs::metadata(path).context("execution grant is unavailable")?;
        ensure!(
            metadata.is_file() && metadata.len() <= MAX_GRANT_BYTES,
            "invalid execution grant file"
        );
        let contents = fs::read(path).context("cannot read execution grant")?;
        Self::parse_at(&contents, upstream, now_unix_ms()?)
    }

    /// Only call this for a trusted local controller document; clients may not supply grants.
    pub fn parse_at(contents: &[u8], upstream: &Url, now: u64) -> Result<Self> {
        ensure!(
            contents.len() <= MAX_GRANT_BYTES as usize,
            "execution grant is too large"
        );
        let value: Value =
            serde_json::from_slice(contents).context("invalid execution grant JSON")?;
        let fields = value
            .as_object()
            .context("execution grant must be an object")?;
        const FIELDS: [&str; 10] = [
            "schema",
            "node_id",
            "model_id",
            "model_sha256",
            "engine_sha256",
            "lease_id",
            "issued_unix_ms",
            "expires_unix_ms",
            "endpoint",
            "max_in_flight",
        ];
        ensure!(
            fields.len() == FIELDS.len() && fields.keys().all(|key| FIELDS.contains(&key.as_str())),
            "execution grant has missing or unknown fields"
        );
        ensure!(
            required_text(&value, "schema")? == SCHEMA,
            "unknown execution grant schema"
        );

        let node_id = required_text(&value, "node_id")?;
        let lease_id = required_text(&value, "lease_id")?;
        let model_id = required_text(&value, "model_id")?;
        let model_sha256 = required_text(&value, "model_sha256")?;
        let engine_sha256 = required_text(&value, "engine_sha256")?;
        ensure!(
            safe_id(node_id) && safe_id(lease_id),
            "invalid execution grant identity"
        );
        ensure!(
            !model_id.is_empty()
                && model_id.len() <= 256
                && !model_id.chars().any(char::is_control),
            "invalid model ID"
        );
        ensure!(
            hex_digest(model_sha256) && hex_digest(engine_sha256),
            "invalid SHA-256 identifier"
        );

        let issued = required_u64(&value, "issued_unix_ms")?;
        let expiry = required_u64(&value, "expires_unix_ms")?;
        ensure!(
            issued <= now && now < expiry,
            "execution grant is not currently valid"
        );
        ensure!(
            expiry
                .checked_sub(issued)
                .is_some_and(|lifetime| lifetime <= MAX_GRANT_LIFETIME_MS),
            "execution grant lifetime exceeds one hour"
        );

        let endpoint = Url::parse(required_text(&value, "endpoint")?)
            .context("invalid execution grant endpoint")?;
        ensure!(
            &endpoint == upstream,
            "execution grant endpoint does not match configured upstream"
        );

        let capacity = required_u64(&value, "max_in_flight")?;
        ensure!(
            (1..=64).contains(&capacity),
            "invalid grant concurrency limit"
        );
        Ok(Self {
            node_id: node_id.to_owned(),
            lease_id: lease_id.to_owned(),
            model_id: model_id.to_owned(),
            model_sha256: model_sha256.to_ascii_lowercase(),
            engine_sha256: engine_sha256.to_ascii_lowercase(),
            expires_unix_ms: expiry,
            max_in_flight: capacity as usize,
        })
    }

    pub fn is_current(&self) -> bool {
        now_unix_ms().is_ok_and(|now| now < self.expires_unix_ms)
    }

    pub fn matches_payload(&self, payload: &[u8]) -> bool {
        serde_json::from_slice::<Value>(payload)
            .ok()
            .and_then(|body| body.get("model").and_then(Value::as_str).map(str::to_owned))
            .is_some_and(|model| model == self.model_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(now: u64) -> Value {
        serde_json::json!({
            "schema": SCHEMA,
            "node_id": "node-1",
            "model_id": "small-model",
            "model_sha256": "a".repeat(64),
            "engine_sha256": "b".repeat(64),
            "lease_id": "lease-1",
            "issued_unix_ms": now - 1000,
            "expires_unix_ms": now + 60000,
            "endpoint": "http://127.0.0.1:8080/",
            "max_in_flight": 2
        })
    }
    fn parse(value: &Value, now: u64) -> Result<ExecutionGrant> {
        ExecutionGrant::parse_at(
            &serde_json::to_vec(value).unwrap(),
            &Url::parse("http://127.0.0.1:8080/").unwrap(),
            now,
        )
    }

    #[test]
    fn accepts_a_bounded_controller_grant() {
        let grant = parse(&document(100_000), 100_000).unwrap();
        assert_eq!(grant.max_in_flight, 2);
        assert!(grant.matches_payload(br#"{"model":"small-model","messages":[]}"#));
        assert!(!grant.matches_payload(br#"{"model":"other"}"#));
        assert!(!grant.matches_payload(b"{}"));
    }

    #[test]
    fn refuses_expiry_future_issuance_and_excess_lifetime() {
        let mut value = document(100_000);
        value["expires_unix_ms"] = (100_000_u64).into();
        assert!(parse(&value, 100_000).is_err());
        value["expires_unix_ms"] = (200_000_u64).into();
        value["issued_unix_ms"] = (101_000_u64).into();
        assert!(parse(&value, 100_000).is_err());
        value["issued_unix_ms"] = (1_u64).into();
        value["expires_unix_ms"] = (4_000_001_u64).into();
        assert!(parse(&value, 100_000).is_err());
    }

    #[test]
    fn refuses_endpoint_switch_and_invalid_claims() {
        let mut value = document(100_000);
        value["endpoint"] = "http://127.0.0.1:9090".into();
        assert!(parse(&value, 100_000).is_err());
        value["endpoint"] = "http://127.0.0.1:8080/".into();
        value["model_sha256"] = "not-a-digest".into();
        assert!(parse(&value, 100_000).is_err());
        value["model_sha256"] = "a".repeat(64).into();
        value["node_id"] = "a/private/path".into();
        assert!(parse(&value, 100_000).is_err());
        value["node_id"] = "node-1".into();
        value["max_in_flight"] = 65.into();
        assert!(parse(&value, 100_000).is_err());
        value["max_in_flight"] = 2.into();
        value["unknown"] = true.into();
        assert!(parse(&value, 100_000).is_err());
    }

    #[test]
    fn refuses_oversized_document() {
        let document = vec![b' '; MAX_GRANT_BYTES as usize + 1];
        assert!(ExecutionGrant::parse_at(
            &document,
            &Url::parse("http://127.0.0.1:8080/").unwrap(),
            100_000
        )
        .is_err());
    }
}
