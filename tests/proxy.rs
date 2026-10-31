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
