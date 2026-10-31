use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::{net::SocketAddr, path::PathBuf};
use twarok::{
    backend::{self, Backend},
    config::Config,
    gguf, proxy,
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
) -> Backend {
    Backend {
        server,
        model,
        port,
        context_size,
        gpu_layers,
        device,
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
        Command::Check {
            server,
            model,
            backend_port,
            context_size,
            gpu_layers,
            device,
        } => {
            let selected = backend(
                server,
                model,
                backend_port,
                context_size,
                gpu_layers,
                device,
            );
            let metadata = selected.validate()?;
            println!("{}", serde_json::to_string_pretty(&metadata)?);
            println!(
                "Local configuration valid; executable capability and inference not verified."
            );
        }
        Command::Managed {
            server,
            model,
            listen,
            backend_port,
            context_size,
            gpu_layers,
            device,
            startup_seconds,
        } => {
            let selected = backend(
                server,
                model,
                backend_port,
                context_size,
                gpu_layers,
                device,
            );
            backend::managed(listen, selected, startup_seconds).await?;
        }
    }
    Ok(())
}
