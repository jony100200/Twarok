use crate::config::Config;
use anyhow::Result;
use async_stream::stream;
use axum::{
    body::{to_bytes, Body},
    extract::State,
    http::{header, Request, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures_util::StreamExt;
use reqwest::{Client, Url};
use serde_json::json;
use std::{sync::Arc, time::Duration};
use tokio::sync::Semaphore;

const MAX_REQUEST_BYTES: usize = 1024 * 1024;
const MAX_IN_FLIGHT: usize = 8;

#[derive(Clone)]
struct AppState {
    client: Client,
    upstream: Url,
    slots: Arc<Semaphore>,
}

pub fn client() -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(600))
        .build()?)
}

pub fn router(config: &Config) -> Result<Router> {
    let state = AppState {
        client: client()?,
        upstream: config.upstream.clone(),
        slots: Arc::new(Semaphore::new(MAX_IN_FLIGHT)),
    };

    Ok(Router::new()
        .route("/twarok/v1/health", get(health))
        .route("/twarok/v1/ready", get(ready))
        .route("/v1/models", get(forward))
        .route("/v1/chat/completions", post(forward))
        .route("/v1/completions", post(forward))
        .route("/v1/embeddings", post(forward))
        .with_state(state))
}

async fn health() -> impl IntoResponse {
    Json(json!({"status": "UP", "mode": "proxy"}))
}

// Upstream reachability is not proof that a model can generate tokens.
async fn ready(State(state): State<AppState>) -> Response {
    let mut target = state.upstream;
    target.set_path("/v1/models");
    match state.client.get(target).send().await {
        Ok(response) if response.status().is_success() => (
            StatusCode::OK,
            Json(json!({"status": "UPSTREAM_RESPONDING"})),
        )
            .into_response(),
        _ => failure(StatusCode::SERVICE_UNAVAILABLE, "upstream unavailable"),
    }
}

fn failure(status: StatusCode, message: &'static str) -> Response {
    (status, Json(json!({"error": {"message": message}}))).into_response()
}

async fn forward(State(state): State<AppState>, request: Request<Body>) -> Response {
    // The permit lives in the streaming response until completion or disconnect.
    let permit = match state.slots.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => return failure(StatusCode::SERVICE_UNAVAILABLE, "gateway at capacity"),
    };

    let (parts, body) = request.into_parts();
    let payload = match to_bytes(body, MAX_REQUEST_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => return failure(StatusCode::PAYLOAD_TOO_LARGE, "request body too large"),
    };

    let mut target = state.upstream;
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
        Err(_) => return failure(StatusCode::BAD_GATEWAY, "upstream request failed"),
    };

    let status = upstream_response.status();
    let upstream_headers = upstream_response.headers().clone();
    let chunks = upstream_response.bytes_stream();
    let bytes = stream! {
        let _permit = permit;
        futures_util::pin_mut!(chunks);
        while let Some(item) = chunks.next().await {
            yield item;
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
