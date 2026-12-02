use axum::{
    http::StatusCode,
    routing::{get, post},
    Router,
};
use std::{net::SocketAddr, time::Duration};
use tokio::net::TcpListener;
use twarok::{
    config::Config,
    execution_grant::{self, ExecutionGrant},
    proxy,
};

async fn spawn(app: Router) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, task)
}

fn grant(addr: SocketAddr, capacity: usize) -> ExecutionGrant {
    let now = execution_grant::now_unix_ms().unwrap();
    let endpoint = format!("http://{addr}");
    let value = serde_json::json!({
        "schema": execution_grant::SCHEMA,
        "node_id": "node-1",
        "model_id": "unit-model",
        "model_sha256": "a".repeat(64),
        "engine_sha256": "b".repeat(64),
        "lease_id": "lease-1",
        "issued_unix_ms": now - 1000,
        "expires_unix_ms": now + 60000,
        "endpoint": endpoint,
        "max_in_flight": capacity
    });
    ExecutionGrant::parse_at(
        &serde_json::to_vec(&value).unwrap(),
        &reqwest::Url::parse(&endpoint).unwrap(),
        now,
    )
    .unwrap()
}

#[tokio::test]
async fn grant_binds_model_and_capacity_to_controller_instruction() {
    let upstream = Router::new()
        .route(
            "/v1/models",
            get(|| async { axum::Json(serde_json::json!({"data":[{"id":"unit-model"}]})) }),
        )
        .route(
            "/v1/chat/completions",
            post(|body: String| async move { body }),
        );
    let (up, worker) = spawn(upstream).await;
    let cfg = Config::new("127.0.0.1:8098".parse().unwrap(), &format!("http://{up}")).unwrap();
    let (addr, gateway) =
        spawn(proxy::router_with_grant(&cfg, Default::default(), Some(grant(up, 1))).unwrap())
            .await;
    let client = reqwest::Client::new();
    let status: serde_json::Value = client
        .get(format!("http://{addr}/twarok/v1/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["mode"], "controller_granted_proxy");
    assert_eq!(status["max_in_flight"], 1);
    assert_eq!(status["execution_grant_active"], true);
    assert!(status.get("model_id").is_none());
    assert_eq!(
        client
            .get(format!("http://{addr}/twarok/v1/ready"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    for body in [r#"{"model":"wrong"}"#, r#"{"messages":[]}"#, "invalid"] {
        let res = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .body(body.to_owned())
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::FORBIDDEN);
    }
    let raw = r#"{"model":"unit-model","messages":[],"stream":false}"#;
    let res = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .body(raw)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(res.text().await.unwrap(), raw);
    gateway.abort();
    worker.abort();
}

#[tokio::test]
async fn readiness_rejects_mismatched_upstream_model() {
    let (up, worker) = spawn(Router::new().route(
        "/v1/models",
        get(|| async { axum::Json(serde_json::json!({"data":[{"id":"other"}]})) }),
    ))
    .await;
    let cfg = Config::new("127.0.0.1:8098".parse().unwrap(), &format!("http://{up}")).unwrap();
    let (addr, gateway) =
        spawn(proxy::router_with_grant(&cfg, Default::default(), Some(grant(up, 2))).unwrap())
            .await;
    let response = reqwest::Client::new()
        .get(format!("http://{addr}/twarok/v1/ready"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    gateway.abort();
    worker.abort();
}

#[tokio::test]
async fn expired_grant_rejects_new_work_and_releases_capacity() {
    let (up, worker) = spawn(Router::new()).await;
    let cfg = Config::new("127.0.0.1:8098".parse().unwrap(), &format!("http://{up}")).unwrap();
    let mut permit = grant(up, 2);
    permit.expires_unix_ms = 1;
    let (addr, gateway) =
        spawn(proxy::router_with_grant(&cfg, Default::default(), Some(permit)).unwrap()).await;
    let client = reqwest::Client::new();
    let response = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .body(r#"{"model":"unit-model"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let stats: serde_json::Value = client
        .get(format!("http://{addr}/twarok/v1/stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stats["in_flight"], 0);
    assert_eq!(stats["failed_total"], 1);
    assert_eq!(
        client
            .get(format!("http://{addr}/twarok/v1/ready"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    gateway.abort();
    worker.abort();
}

#[tokio::test]
async fn no_grant_keeps_existing_standalone_proxy_contract() {
    let (up, worker) = spawn(Router::new()).await;
    let cfg = Config::new("127.0.0.1:8098".parse().unwrap(), &format!("http://{up}")).unwrap();
    let (addr, gateway) = spawn(proxy::router(&cfg).unwrap()).await;
    let client = reqwest::Client::new();
    let status: serde_json::Value = client
        .get(format!("http://{addr}/twarok/v1/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["mode"], "standalone_proxy");
    assert_eq!(status["execution_grant_active"], false);
    tokio::time::sleep(Duration::from_millis(1)).await;
    gateway.abort();
    worker.abort();
}
