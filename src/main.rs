use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::net::SocketAddr;
use twarok::{config::Config, proxy};

#[derive(Parser)]
#[command(name = "twarok", about = "Local Rust inference transport")]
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
    }
    Ok(())
}
