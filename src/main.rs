use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::{net::SocketAddr, path::PathBuf};
use twarok::{
    backend::{self, Backend},
    config::Config,
    gguf,
    probe::{self, BackendKind},
    proxy,
};

#[derive(Parser)]
#[command(
    name = "twarok",
    about = "Standalone Rust transport for local inference"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Serve {
        #[arg(long, default_value = "127.0.0.1:8098")]
        listen: SocketAddr,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        upstream: String,
    },
    Doctor {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        upstream: String,
    },
    Inspect {
        #[arg(value_name = "MODEL.GGUF")]
        model: PathBuf,
    },
    Probe {
        #[arg(long, value_name = "PATH")]
        server: PathBuf,
    },
    Check {
        #[arg(long, value_name = "PATH")]
        server: PathBuf,
        #[arg(long, value_name = "MODEL.GGUF")]
        model: PathBuf,
        #[arg(long, default_value_t = 8099)]
        backend_port: u16,
        #[arg(long, default_value_t = 4096)]
        context_size: u32,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long)]
        device: Option<String>,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
    },
    Managed {
        #[arg(long, value_name = "PATH")]
        server: PathBuf,
        #[arg(long, value_name = "MODEL.GGUF")]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8098")]
        listen: SocketAddr,
        #[arg(long, default_value_t = 8099)]
        backend_port: u16,
        #[arg(long, default_value_t = 4096)]
        context_size: u32,
        #[arg(long, default_value_t = 0)]
        gpu_layers: u32,
        #[arg(long)]
        device: Option<String>,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        #[arg(long, default_value_t = 120)]
        startup_seconds: u64,
    },
}

fn backend(
    server: PathBuf,
    model: PathBuf,
    port: u16,
    context_size: u32,
    gpu_layers: u32,
    device: Option<String>,
    kind: BackendKind,
) -> Backend {
    Backend {
        server,
        model,
        port,
        context_size,
        gpu_layers,
        device,
        kind,
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Serve { listen, upstream } => {
            let config = Config::new(listen, &upstream)?;
            let listener = tokio::net::TcpListener::bind(config.listen).await?;
            println!("Twarok proxy listening on {}", config.listen);
            axum::serve(listener, proxy::router(&config)?)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await?;
        }
        Command::Doctor { upstream } => {
            let config = Config::new("127.0.0.1:8098".parse()?, &upstream)?;
            let mut target = config.upstream;
            target.set_path("/v1/models");
            let response = proxy::client()?.get(target).send().await?;
            if !response.status().is_success() {
                bail!("upstream models endpoint returned {}", response.status());
            }
            let models: serde_json::Value = response.json().await?;
            let count = models["data"].as_array().map_or(0, Vec::len);
            println!("Upstream responded; models advertised: {count}. Generation not verified.");
        }
        Command::Inspect { model } => {
            println!("{}", serde_json::to_string_pretty(&gguf::inspect(&model)?)?);
        }
        Command::Probe { server } => {
            let report = probe::probe_server_binary(&server).await?;
            println!("{}", serde_json::to_string_pretty(&report.to_json())?);
        }
        Command::Check {
            server,
            model,
            backend_port,
            context_size,
            gpu_layers,
            device,
            backend: kind,
        } => {
            let selected = backend(
                server,
                model,
                backend_port,
                context_size,
                gpu_layers,
                device,
                kind,
            );
            let (_, evidence) = selected.preflight().await?;
            println!("{}", serde_json::to_string_pretty(&evidence)?);
        }
        Command::Managed {
            server,
            model,
            listen,
            backend_port,
            context_size,
            gpu_layers,
            device,
            backend: kind,
            startup_seconds,
        } => {
            let selected = backend(
                server,
                model,
                backend_port,
                context_size,
                gpu_layers,
                device,
                kind,
            );
            backend::managed(listen, selected, startup_seconds).await?;
        }
    }
    Ok(())
}
