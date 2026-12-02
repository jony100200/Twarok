use async_stream::stream;
use axum::{
    body::{Body, Bytes},
    http::{header, StatusCode},
    routing::{get, post},
    Router,
};
use std::{net::SocketAddr, time::Duration};
use tokio::{net::TcpListener, task::JoinHandle};
use twarok::{config::Config, proxy};

async fn spawn(app: Router) -> (SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, task)
}

#[tokio::test]
async fn forwards_models_and_preserves_upstream_errors() {
    let upstream = Router::new()
        .route(
            "/v1/models",
            get(|| async { axum::Json(serde_json::json!({"data": [{"id": "test-model"}]})) }),
        )
        .route(
            "/v1/embeddings",
            post(|| async {
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "invalid embedding request",
                )
            }),
        );
    let (upstream_addr, upstream_task) = spawn(upstream).await;
    let config = Config::new(
        "127.0.0.1:8098".parse().unwrap(),
        &format!("http://{upstream_addr}"),
    )
    .unwrap();
    let (address, gateway_task) = spawn(proxy::router(&config).unwrap()).await;

    let client = reqwest::Client::new();
    let models = client
        .get(format!("http://{address}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(models.status(), StatusCode::OK);
    let content: serde_json::Value = models.json().await.unwrap();
    assert_eq!(content["data"][0]["id"], "test-model");

    let error = client
        .post(format!("http://{address}/v1/embeddings"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(error.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(error.text().await.unwrap(), "invalid embedding request");

    gateway_task.abort();
    upstream_task.abort();
}

#[tokio::test]
async fn forwards_sse_without_waiting_for_the_end() {
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let chunks = stream! {
                yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: {\"part\":1}\n\n"));
                tokio::time::sleep(Duration::from_millis(400)).await;
                yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
            };
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                Body::from_stream(chunks),
            )
        }),
    );
    let (upstream_addr, upstream_task) = spawn(upstream).await;
    let config = Config::new(
        "127.0.0.1:8098".parse().unwrap(),
        &format!("http://{upstream_addr}"),
    )
    .unwrap();
    let (address, gateway_task) = spawn(proxy::router(&config).unwrap()).await;

    let mut response = reqwest::Client::new()
        .post(format!("http://{address}/v1/chat/completions"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );
    let first = tokio::time::timeout(Duration::from_secs(3), response.chunk())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(&first[..], b"data: {\"part\":1}\n\n");
    let second = response.chunk().await.unwrap().unwrap();
    assert_eq!(&second[..], b"data: [DONE]\n\n");

    gateway_task.abort();
    upstream_task.abort();
}

#[tokio::test]
async fn rejects_oversized_input_and_unknown_routes() {
    let (upstream_addr, upstream_task) = spawn(Router::new()).await;
    let config = Config::new(
        "127.0.0.1:8098".parse().unwrap(),
        &format!("http://{upstream_addr}"),
    )
    .unwrap();
    let (address, gateway_task) = spawn(proxy::router(&config).unwrap()).await;
    let client = reqwest::Client::new();

    let large = client
        .post(format!("http://{address}/v1/chat/completions"))
        .body(vec![b'a'; 1024 * 1024 + 1])
        .send()
        .await
        .unwrap();
    assert_eq!(large.status(), StatusCode::PAYLOAD_TOO_LARGE);

    let unknown = client
        .get(format!("http://{address}/ks/v1/private"))
        .send()
        .await
        .unwrap();
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);

    gateway_task.abort();
    upstream_task.abort();
}

#[tokio::test]
async fn limits_reject_unbounded_and_inconsistent_values() {
    let config = Config::new("127.0.0.1:8098".parse().unwrap(), "http://127.0.0.1:8080").unwrap();
    for limits in [
        proxy::ProxyLimits {
            max_in_flight: 0,
            ..Default::default()
        },
        proxy::ProxyLimits {
            max_in_flight: 65,
            ..Default::default()
        },
        proxy::ProxyLimits {
            upstream_timeout_seconds: 4,
            ..Default::default()
        },
        proxy::ProxyLimits {
            stream_idle_seconds: 301,
            ..Default::default()
        },
        proxy::ProxyLimits {
            stream_idle_seconds: 30,
            upstream_timeout_seconds: 10,
            ..Default::default()
        },
    ] {
        assert!(proxy::router_with_limits(&config, limits).is_err());
    }
}

#[tokio::test]
async fn capacity_is_held_until_stream_disconnection_and_then_released() {
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let frames = stream! {
                yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: first\\n\\n"));
                tokio::time::sleep(Duration::from_secs(3)).await;
                yield Ok(Bytes::from_static(b"data: [DONE]\\n\\n"));
            };
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                Body::from_stream(frames),
            )
        }),
    );
    let (upstream_addr, upstream_task) = spawn(upstream).await;
    let config = Config::new(
        "127.0.0.1:8098".parse().unwrap(),
        &format!("http://{upstream_addr}"),
    )
    .unwrap();
    let limits = proxy::ProxyLimits {
        max_in_flight: 1,
        upstream_timeout_seconds: 5,
        stream_idle_seconds: 5,
    };
    let (address, gateway_task) = spawn(proxy::router_with_limits(&config, limits).unwrap()).await;
    let client = reqwest::Client::new();
    let mut first = client
        .post(format!("http://{address}/v1/chat/completions"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    assert!(first.chunk().await.unwrap().is_some());
    let stats = client
        .get(format!("http://{address}/twarok/v1/stats"))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(stats["in_flight"], 1);
    let busy = client
        .post(format!("http://{address}/v1/chat/completions"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
    drop(first);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let stats = client
            .get(format!("http://{address}/twarok/v1/stats"))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap();
        if stats["in_flight"] == 0 {
            assert_eq!(stats["cancelled_total"], 1);
            assert_eq!(stats["rejected_capacity_total"], 1);
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "disconnect did not release gateway slot"
        );
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    gateway_task.abort();
    upstream_task.abort();
}

#[tokio::test]
async fn stalled_stream_is_aborted_with_bounded_idle_timeout() {
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let frames = stream! {
                yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: first\\n\\n"));
                tokio::time::sleep(Duration::from_secs(3)).await;
                yield Ok(Bytes::from_static(b"data: [DONE]\\n\\n"));
            };
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                Body::from_stream(frames),
            )
        }),
    );
    let (upstream_addr, upstream_task) = spawn(upstream).await;
    let config = Config::new(
        "127.0.0.1:8098".parse().unwrap(),
        &format!("http://{upstream_addr}"),
    )
    .unwrap();
    let (address, gateway_task) = spawn(
        proxy::router_with_limits(
            &config,
            proxy::ProxyLimits {
                max_in_flight: 1,
                upstream_timeout_seconds: 5,
                stream_idle_seconds: 1,
            },
        )
        .unwrap(),
    )
    .await;
    let client = reqwest::Client::new();
    let mut response = client
        .post(format!("http://{address}/v1/chat/completions"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.chunk().await.unwrap().is_some());
    let second = tokio::time::timeout(Duration::from_secs(3), response.chunk())
        .await
        .unwrap();
    assert!(
        second.is_err(),
        "timeout must interrupt stalled response stream"
    );
    let stats = client
        .get(format!("http://{address}/twarok/v1/stats"))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(stats["upstream_timeout_total"], 1);
    assert_eq!(stats["in_flight"], 0);
    gateway_task.abort();
    upstream_task.abort();
}

#[tokio::test]
async fn rejects_oversized_upstream_content_length() {
    let upstream = Router::new().route(
        "/v1/models",
        get(|| async {
            axum::http::Response::builder()
                .header(header::CONTENT_LENGTH, "33554433")
                .body(Body::from("short"))
                .unwrap()
        }),
    );
    let (upstream_addr, upstream_task) = spawn(upstream).await;
    let config = Config::new(
        "127.0.0.1:8098".parse().unwrap(),
        &format!("http://{upstream_addr}"),
    )
    .unwrap();
    let (address, gateway_task) = spawn(proxy::router(&config).unwrap()).await;
    let client = reqwest::Client::new();

    let response = client
        .get(format!("http://{address}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let stats = client
        .get(format!("http://{address}/twarok/v1/stats"))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(stats["failed_total"], 1);
    assert_eq!(stats["in_flight"], 0);

    gateway_task.abort();
    upstream_task.abort();
}

#[tokio::test]
async fn oversized_chunked_stream_fails_and_releases_capacity() {
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let chunks = stream! {
                for _ in 0..33 {
                    yield Ok::<Bytes, std::io::Error>(Bytes::from(vec![b'x'; 1024 * 1024]));
                }
            };
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                Body::from_stream(chunks),
            )
        }),
    );
    let (upstream_addr, upstream_task) = spawn(upstream).await;
    let config = Config::new(
        "127.0.0.1:8098".parse().unwrap(),
        &format!("http://{upstream_addr}"),
    )
    .unwrap();
    let (address, gateway_task) = spawn(proxy::router(&config).unwrap()).await;
    let client = reqwest::Client::new();

    let response = client
        .post(format!("http://{address}/v1/chat/completions"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response.bytes().await.is_err(),
        "oversized stream must fail"
    );
    let stats = client
        .get(format!("http://{address}/twarok/v1/stats"))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(stats["failed_total"], 1);
    assert_eq!(stats["in_flight"], 0);

    gateway_task.abort();
    upstream_task.abort();
}

#[tokio::test]
async fn forwards_decision_scoring_to_the_native_engine() {
    let upstream = Router::new().route(
        "/v1/decision",
        post(|| async { axum::Json(serde_json::json!({"choice": 1, "scores": [0.1, 0.9]})) }),
    );
    let (upstream_addr, upstream_task) = spawn(upstream).await;
    let config = Config::new(
        "127.0.0.1:8098".parse().unwrap(),
        &format!("http://{upstream_addr}"),
    )
    .unwrap();
    let (address, gateway_task) = spawn(proxy::router(&config).unwrap()).await;

    let response = reqwest::Client::new()
        .post(format!("http://{address}/v1/decision"))
        .body(r#"{"prompt":"pick one","choices":["a","b"]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let content: serde_json::Value = response.json().await.unwrap();
    assert_eq!(content["choice"], 1);

    let unrouted = reqwest::Client::new()
        .get(format!("http://{address}/v1/decision"))
        .send()
        .await
        .unwrap();
    assert_eq!(unrouted.status(), StatusCode::METHOD_NOT_ALLOWED);

    gateway_task.abort();
    upstream_task.abort();
}

#[tokio::test]
async fn tool_plan_uses_native_boolean_decisions_and_preserves_permissions() {
    let upstream = Router::new().route(
        "/v1/decision",
        post(|axum::Json(req): axum::Json<serde_json::Value>| async move {
            assert_eq!(req["questions"]["family_0"]["type"], "noul");
            assert_eq!(req["questions"]["family_1"]["type"], "noul");
            assert!(req.get("tools").is_none());
            axum::Json(serde_json::json!({"answers":{"family_0":{"noul":0.97},"family_1":{"noul":0.03}},"usage":{"input_tokens":45,"output_tokens":0}}))
        }),
    );
    let (upstream_addr, upstream_task) = spawn(upstream).await;
    let config = Config::new(
        "127.0.0.1:8098".parse().unwrap(),
        &format!("http://{upstream_addr}"),
    )
    .unwrap();
    let (address, gateway_task) = spawn(proxy::router(&config).unwrap()).await;
    let input = serde_json::json!({
        "model":"decision-model","task":"read source",
        "allowed_tools":["read","render"],"required_tools":[],
        "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}},{"type":"function","function":{"name":"render"}},{"type":"function","function":{"name":"unapproved"}}],
        "families":[{"description":"read source","tools":["read"]},{"description":"render media","tools":["render"]}]
    });
    let resp = reqwest::Client::new()
        .post(format!("http://{address}/twarok/v1/tool-plan"))
        .json(&input)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let result = resp.json::<serde_json::Value>().await.unwrap();
    assert_eq!(result["status"], "selected");
    assert_eq!(
        result["tools"],
        serde_json::json!([input["tools"][0].clone()])
    );
    assert_eq!(result["decision_usage"]["input_tokens"], 45);
    assert!(result["net_token_savings"].is_null());
    gateway_task.abort();
    upstream_task.abort();
}
