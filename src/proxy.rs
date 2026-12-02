use crate::{config::Config, execution_grant::ExecutionGrant};
use anyhow::Result;
use async_stream::stream;
use axum::{
    body::{to_bytes, Body, Bytes},
    extract::State,
    http::{header, Request, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures_util::StreamExt;
use reqwest::{Client, Url};
use serde_json::json;
use std::{
    io,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    time::timeout,
};

const MAX_REQUEST_BYTES: usize = 1024 * 1024;
const MAX_RESPONSE_BYTES: usize = 32 * 1024 * 1024;
/// Local gateway policy. No queue is formed: requests are admitted or refused.
#[derive(Clone, Copy, Debug)]
pub struct ProxyLimits {
    pub max_in_flight: usize,
    pub upstream_timeout_seconds: u64,
    pub stream_idle_seconds: u64,
}

impl Default for ProxyLimits {
    fn default() -> Self {
        Self {
            max_in_flight: 8,
            upstream_timeout_seconds: 600,
            stream_idle_seconds: 120,
        }
    }
}

impl ProxyLimits {
    fn validate(self) -> Result<Self> {
        anyhow::ensure!(
            (1..=64).contains(&self.max_in_flight),
            "max_in_flight must be 1..64"
        );
        anyhow::ensure!(
            (5..=600).contains(&self.upstream_timeout_seconds),
            "upstream timeout must be 5..600 seconds"
        );
        anyhow::ensure!(
            (1..=300).contains(&self.stream_idle_seconds)
                && self.stream_idle_seconds <= self.upstream_timeout_seconds,
            "stream idle timeout must be 1..300 seconds and no greater than upstream timeout"
        );
        Ok(self)
    }
}

#[derive(Default)]
struct Counters {
    active: AtomicUsize,
    admitted: AtomicU64,
    completed: AtomicU64,
    cancelled: AtomicU64,
    failed: AtomicU64,
    rejected_capacity: AtomicU64,
    rejected_payload: AtomicU64,
    upstream_timeout: AtomicU64,
}

impl Counters {
    fn report(&self, capacity: usize) -> serde_json::Value {
        json!({
            "schema": "twarok.gateway_stats.v1",
            "capacity": capacity,
            "in_flight": self.active.load(Ordering::Relaxed),
            "admitted_total": self.admitted.load(Ordering::Relaxed),
            "completed_total": self.completed.load(Ordering::Relaxed),
            "cancelled_total": self.cancelled.load(Ordering::Relaxed),
            "failed_total": self.failed.load(Ordering::Relaxed),
            "rejected_capacity_total": self.rejected_capacity.load(Ordering::Relaxed),
            "rejected_payload_total": self.rejected_payload.load(Ordering::Relaxed),
            "upstream_timeout_total": self.upstream_timeout.load(Ordering::Relaxed),
            "note": "Process-local request lifecycle counters, not native GPU usage, model progress, or cluster scheduling."
        })
    }
}

enum Completion {
    Completed,
    Failed,
    TimedOut,
    RejectedPayload,
}

/// Tracks one admitted request through the streamed response. Client disconnect
/// drops this lease and the permit, releasing capacity without affecting upstream
/// processes or other requests.
struct RequestLease {
    counters: Arc<Counters>,
    _permit: OwnedSemaphorePermit,
    finished: bool,
}

impl RequestLease {
    fn new(counters: Arc<Counters>, permit: OwnedSemaphorePermit) -> Self {
        counters.admitted.fetch_add(1, Ordering::Relaxed);
        counters.active.fetch_add(1, Ordering::Relaxed);
        Self {
            counters,
            _permit: permit,
            finished: false,
        }
    }

    fn finish(&mut self, outcome: Completion) {
        if self.finished {
            return;
        }
        self.finished = true;
        let counter = match outcome {
            Completion::Completed => &self.counters.completed,
            Completion::Failed => &self.counters.failed,
            Completion::TimedOut => &self.counters.upstream_timeout,
            Completion::RejectedPayload => &self.counters.rejected_payload,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for RequestLease {
    fn drop(&mut self) {
        self.counters.active.fetch_sub(1, Ordering::Relaxed);
        if !self.finished {
            self.counters.cancelled.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[derive(Clone)]
struct AppState {
    client: Client,
    upstream: Url,
    slots: Arc<Semaphore>,
    stats: Arc<Counters>,
    limits: ProxyLimits,
    grant: Option<ExecutionGrant>,
}

pub fn client() -> Result<Client> {
    client_with_timeout(600)
}

fn client_with_timeout(seconds: u64) -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(seconds))
        .build()?)
}

pub fn router(config: &Config) -> Result<Router> {
    router_with_limits(config, ProxyLimits::default())
}

pub fn router_with_limits(config: &Config, limits: ProxyLimits) -> Result<Router> {
    router_with_grant(config, limits, None)
}

pub fn router_with_grant(
    config: &Config,
    limits: ProxyLimits,
    grant: Option<ExecutionGrant>,
) -> Result<Router> {
    let mut limits = limits.validate()?;
    if let Some(bound) = &grant {
        limits.max_in_flight = limits.max_in_flight.min(bound.max_in_flight);
    }
    let state = AppState {
        client: client_with_timeout(limits.upstream_timeout_seconds)?,
        upstream: config.upstream.clone(),
        slots: Arc::new(Semaphore::new(limits.max_in_flight)),
        stats: Arc::new(Counters::default()),
        limits,
        grant,
    };

    Ok(Router::new()
        .route("/twarok/v1/health", get(health))
        .route("/twarok/v1/ready", get(ready))
        // Clients written for llama.cpp or other OpenAI-style servers probe /health before sending
        // work. It answers like /twarok/v1/ready: 200 only when the engine behind the gateway does.
        .route("/health", get(ready))
        .route("/twarok/v1/stats", get(stats))
        .route("/twarok/v1/status", get(status))
        .route("/v1/models", get(forward))
        .route("/v1/chat/completions", post(forward))
        .route("/v1/completions", post(forward))
        .route("/v1/embeddings", post(forward))
        .route("/v1/decision", post(forward))
        .route("/twarok/v1/tool-plan", post(tool_plan))
        // Engine counters (Prometheus text), read-only: expert-cache hit rate
        // and token totals, so a client sees the same numbers the operator does.
        .route("/metrics", get(forward))
        .with_state(Arc::new(state)))
}

async fn health() -> impl IntoResponse {
    Json(json!({"status": "UP", "mode": "proxy"}))
}

async fn stats(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.stats.report(state.limits.max_in_flight))
}

async fn status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let bounded = state.grant.as_ref();
    Json(json!({
        "schema": "twarok.gateway_status.v1",
        "mode": if bounded.is_some() { "controller_granted_proxy" } else { "standalone_proxy" },
        "execution_grant_active": bounded.is_some_and(ExecutionGrant::is_current),
        "max_in_flight": state.limits.max_in_flight,
        "model_bytes_verified": false,
        "gpu_lease_verified": false,
        "note": "Controller-provided grant claims are not independent attestation of loaded weights or GPU allocation."
    }))
}

// Discovery reachability and the granted model ID are not proof of token generation.
async fn ready(State(state): State<Arc<AppState>>) -> Response {
    if state
        .grant
        .as_ref()
        .is_some_and(|grant| !grant.is_current())
    {
        return failure(StatusCode::SERVICE_UNAVAILABLE, "execution grant expired");
    }
    let mut target = state.upstream.clone();
    target.set_path("/v1/models");
    match state
        .client
        .get(target)
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(response) if response.status().is_success() => {
            if let Some(grant) = &state.grant {
                // Do not trust an upstream model list to be small or to identify a
                // model just because /v1/models returned 200.
                if response.content_length().is_some_and(|n| n > 64 * 1024) {
                    return failure(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "upstream model discovery is too large",
                    );
                }
                let mut chunks = response.bytes_stream();
                let mut bytes = Vec::new();
                while let Some(chunk) = chunks.next().await {
                    let Ok(chunk) = chunk else {
                        return failure(
                            StatusCode::SERVICE_UNAVAILABLE,
                            "upstream model discovery failed",
                        );
                    };
                    if bytes.len() + chunk.len() > 64 * 1024 {
                        return failure(
                            StatusCode::SERVICE_UNAVAILABLE,
                            "upstream model discovery is too large",
                        );
                    }
                    bytes.extend_from_slice(&chunk);
                }
                let Ok(models) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
                    return failure(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "upstream model discovery is invalid",
                    );
                };
                let advertised = models["data"].as_array().is_some_and(|models| {
                    models
                        .iter()
                        .any(|item| item["id"].as_str() == Some(&grant.model_id))
                });
                if !advertised {
                    return failure(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "granted model not advertised",
                    );
                }
            }
            (
                StatusCode::OK,
                Json(json!({"status": "UPSTREAM_RESPONDING"})),
            )
                .into_response()
        }
        _ => failure(StatusCode::SERVICE_UNAVAILABLE, "upstream unavailable"),
    }
}

fn failure(status: StatusCode, message: &'static str) -> Response {
    (status, Json(json!({"error": {"message": message}}))).into_response()
}

/// Explicit planning call. The original chat endpoint and tool execution are unchanged.
async fn tool_plan(State(state): State<Arc<AppState>>, request: Request<Body>) -> Response {
    let mut lease = match admit(&state) {
        Ok(lease) => lease,
        Err(response) => return *response,
    };
    let (mut parts, body) = request.into_parts();
    let payload = match to_bytes(body, MAX_REQUEST_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => {
            lease.finish(Completion::RejectedPayload);
            return failure(StatusCode::PAYLOAD_TOO_LARGE, "request body too large");
        }
    };
    let input = match serde_json::from_slice::<serde_json::Value>(&payload) {
        Ok(value) => value,
        Err(_) => {
            lease.finish(Completion::RejectedPayload);
            return failure(StatusCode::BAD_REQUEST, "invalid tool plan JSON");
        }
    };
    let plan = match crate::tool_plan::ToolPlan::prepare(&input) {
        Ok(value) => value,
        Err(error) => {
            lease.finish(Completion::RejectedPayload);
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error":{"message":error.to_string()}})),
            )
                .into_response();
        }
    };
    // Reuse the gateway's admission limits, grant validation, auth forwarding and timeout.
    parts.uri = "/v1/decision".parse().expect("fixed URI");
    parts.headers.insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    let decision_payload = Bytes::from(plan.decision.to_string());
    let response = forward_payload(state, parts, decision_payload, lease).await;
    if matches!(
        response.status(),
        StatusCode::FORBIDDEN
            | StatusCode::UNAUTHORIZED
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::TOO_MANY_REQUESTS
    ) {
        return response;
    }
    let answer = if response.status().is_success() {
        to_bytes(response.into_body(), 128 * 1024)
            .await
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
    } else {
        None
    };
    Json(plan.resolve(answer.as_ref())).into_response()
}

async fn forward(State(state): State<Arc<AppState>>, request: Request<Body>) -> Response {
    let mut lease = match admit(&state) {
        Ok(lease) => lease,
        Err(response) => return *response,
    };
    let (parts, body) = request.into_parts();
    let payload = match to_bytes(body, MAX_REQUEST_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => {
            lease.finish(Completion::RejectedPayload);
            return failure(StatusCode::PAYLOAD_TOO_LARGE, "request body too large");
        }
    };

    forward_payload(state, parts, payload, lease).await
}

fn admit(state: &AppState) -> std::result::Result<RequestLease, Box<Response>> {
    let permit = match state.slots.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            state
                .stats
                .rejected_capacity
                .fetch_add(1, Ordering::Relaxed);
            return Err(Box::new(failure(
                StatusCode::SERVICE_UNAVAILABLE,
                "gateway at capacity",
            )));
        }
    };
    Ok(RequestLease::new(state.stats.clone(), permit))
}

async fn forward_payload(
    state: Arc<AppState>,
    parts: axum::http::request::Parts,
    payload: Bytes,
    mut lease: RequestLease,
) -> Response {
    if let Some(grant) = &state.grant {
        if !grant.is_current() {
            lease.finish(Completion::Failed);
            return failure(StatusCode::SERVICE_UNAVAILABLE, "execution grant expired");
        }
        if parts.method == axum::http::Method::POST && !grant.matches_payload(&payload) {
            lease.finish(Completion::Failed);
            return failure(StatusCode::FORBIDDEN, "requested model is not authorised");
        }
    }

    let mut target = state.upstream.clone();
    target.set_path(parts.uri.path());
    target.set_query(parts.uri.query());

    let mut upstream_request = state.client.request(parts.method, target).body(payload);
    for name in [header::ACCEPT, header::AUTHORIZATION, header::CONTENT_TYPE] {
        if let Some(value) = parts.headers.get(&name) {
            upstream_request = upstream_request.header(name, value.clone());
        }
    }

    let upstream_response = match upstream_request.send().await {
        Ok(response) => response,
        Err(error) => {
            if error.is_timeout() {
                lease.finish(Completion::TimedOut);
                return failure(StatusCode::GATEWAY_TIMEOUT, "upstream request timed out");
            }
            lease.finish(Completion::Failed);
            return failure(StatusCode::BAD_GATEWAY, "upstream request failed");
        }
    };

    if upstream_response
        .content_length()
        .is_some_and(|size| size > MAX_RESPONSE_BYTES as u64)
    {
        lease.finish(Completion::Failed);
        return failure(StatusCode::BAD_GATEWAY, "upstream response too large");
    }

    let status = upstream_response.status();
    let upstream_headers = upstream_response.headers().clone();
    let chunks = upstream_response.bytes_stream();
    let idle = Duration::from_secs(state.limits.stream_idle_seconds);
    let bytes = stream! {
        futures_util::pin_mut!(chunks);
        let mut remaining = MAX_RESPONSE_BYTES;
        loop {
            match timeout(idle, chunks.next()).await {
                Ok(Some(Ok(chunk))) => {
                    if chunk.len() > remaining {
                        lease.finish(Completion::Failed);
                        yield Err(io::Error::other("upstream response exceeded limit"));
                        break;
                    }
                    remaining -= chunk.len();
                    yield Ok::<Bytes, io::Error>(chunk);
                },
                Ok(Some(Err(_))) => {
                    lease.finish(Completion::Failed);
                    yield Err(io::Error::other("upstream stream failed"));
                    break;
                }
                Ok(None) => {
                    lease.finish(Completion::Completed);
                    break;
                }
                Err(_) => {
                    lease.finish(Completion::TimedOut);
                    yield Err(io::Error::new(io::ErrorKind::TimedOut, "upstream stream idle timeout"));
                    break;
                }
            }
        }
    };

    let mut response = Response::new(Body::from_stream(bytes));
    *response.status_mut() = status;
    for name in [
        header::CONTENT_TYPE,
        header::CONTENT_ENCODING,
        header::CACHE_CONTROL,
        header::RETRY_AFTER,
        header::WWW_AUTHENTICATE,
    ] {
        if let Some(value) = upstream_headers.get(&name) {
            response.headers_mut().insert(name, value.clone());
        }
    }
    response
}
