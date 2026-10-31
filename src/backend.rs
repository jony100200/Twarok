use crate::{config::Config, gguf, proxy};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::{
    ffi::OsString,
    fs,
    net::SocketAddr,
    path::PathBuf,
    process::Stdio,
    time::{Duration, Instant},
};
use tokio::{net::TcpListener, process::{Child, Command}, time::sleep};

#[derive(Debug, Clone)]
pub struct Backend {
    pub server: PathBuf,
    pub model: PathBuf,
    pub port: u16,
    pub context_size: u32,
    pub gpu_layers: u32,
    pub device: Option<String>,
}

impl Backend {
    pub fn validate(&self) -> Result<Value> {
        self.validate_options()?;
        ensure!(fs::metadata(&self.server).context("server binary missing")?.is_file(), "server is not a file");
        ensure!(fs::metadata(&self.model).context("model file missing")?.is_file(), "model is not a file");
        gguf::inspect(&self.model)
    }

    fn validate_options(&self) -> Result<()> {
        ensure!(self.port > 0, "backend port must be non-zero");
        ensure!((256..=1_048_576).contains(&self.context_size), "invalid context size");
        ensure!(self.gpu_layers <= 100_000, "invalid GPU layer count");
        if let Some(device) = &self.device {
            ensure!(
                !device.is_empty()
                    && device.len() <= 64
                    && device.chars().all(|c| c.is_ascii_alphanumeric() || "-_:.".contains(c)),
                "invalid device name"
            );
        }
        Ok(())
    }

    pub fn arguments(&self) -> Result<Vec<OsString>> {
        self.validate_options()?;
        let mut args = vec![
            OsString::from("--model"),
            self.model.as_os_str().to_owned(),
            OsString::from("--host"),
            OsString::from("127.0.0.1"),
            OsString::from("--port"),
            OsString::from(self.port.to_string()),
            OsString::from("--ctx-size"),
            OsString::from(self.context_size.to_string()),
            OsString::from("--n-gpu-layers"),
            OsString::from(self.gpu_layers.to_string()),
        ];
        if let Some(device) = &self.device {
            args.extend([OsString::from("--device"), OsString::from(device)]);
        }
        Ok(args)
    }
}

async fn wait_ready(child: &mut Child, port: u16, seconds: u64) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let url = format!("http://127.0.0.1:{port}/health");
    let client = proxy::client()?;
    loop {
        if let Some(status) = child.try_wait()? {
            bail!("native backend exited before becoming ready: {status}");
        }
        if let Ok(response) = client
            .get(&url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            if response.status().is_success() {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            bail!("native backend did not become ready before deadline");
        }
        sleep(Duration::from_millis(300)).await;
    }
}

// This process owns only the child it created. Never discovers or kills other workers.
pub async fn managed(
    listen: SocketAddr,
    backend: Backend,
    startup_seconds: u64,
) -> Result<()> {
    ensure!((5..=600).contains(&startup_seconds), "startup timeout must be 5..600 seconds");
    backend.validate()?;
    let config = Config::new(listen, &format!("http://127.0.0.1:{}", backend.port))?;

    let listener = TcpListener::bind(config.listen)
        .await
        .context("Twarok listener port unavailable")?;
    // Refuse to adopt an existing listener or another application's model service.
    let reservation = std::net::TcpListener::bind(("127.0.0.1", backend.port))
        .context("native backend port is already occupied")?;

    let mut command = Command::new(&backend.server);
    command
        .args(backend.arguments()?)
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .kill_on_drop(true);
    drop(reservation);
    let mut child = command.spawn().context("failed to start native inference backend")?;

    if let Err(error) = wait_ready(&mut child, backend.port, startup_seconds).await {
        let _ = child.start_kill();
        let _ = child.wait().await;
        return Err(error);
    }

    println!("Twarok serving on {} with a managed local backend", config.listen);
    let router = proxy::router(&config)?;
    let unexpected_exit = tokio::select! {
        signal = tokio::signal::ctrl_c() => {
            signal.context("failed to receive shutdown signal")?;
            None
        }
        status = child.wait() => {
            Some(status.context("failed to wait for backend")?)
        }
        served = axum::serve(listener, router) => {
            served.context("Twarok HTTP server failed")?;
            None
        }
    };
    if let Some(status) = unexpected_exit {
        bail!("managed backend exited: {status}");
    }
    let _ = child.start_kill();
    let _ = child.wait().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn backend() -> Backend {
        Backend {
            server: PathBuf::from("llama-server"),
            model: PathBuf::from("example.gguf"),
            port: 8099,
            context_size: 4096,
            gpu_layers: 0,
            device: None,
        }
    }

    #[test]
    fn builds_explicit_local_argv_without_shells() {
        let args = backend().arguments().unwrap();
        assert_eq!(args[0], "--model");
        assert_eq!(args[1], Path::new("example.gguf").as_os_str());
        assert_eq!(args[3], "127.0.0.1");
        assert_eq!(args[5], "8099");
        assert!(!args.iter().any(|arg| arg == "--rpc"));
    }

    #[test]
    fn rejects_unbounded_options() {
        let mut value = backend();
        value.port = 0;
        assert!(value.arguments().is_err());
        value.port = 8099;
        value.context_size = 0;
        assert!(value.arguments().is_err());
        value.context_size = 4096;
        value.device = Some("SYCL0;shutdown".into());
        assert!(value.arguments().is_err());
    }
}
