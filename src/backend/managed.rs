//! `twarok managed`: launch the native engine as an owned child, preflight it,
//! and serve it through the gateway with receipts.

#[allow(unused_imports)]
use super::native_log::*;
#[allow(unused_imports)]
use super::process::*;
#[allow(unused_imports)]
use super::smoke::*;
#[allow(unused_imports)]
use super::watchdog::*;
use super::*;

pub async fn managed(
    listen: SocketAddr,
    backend: Backend,
    startup_seconds: u64,
    memory_profile: MemoryProfile,
    serving: ServingOptions,
) -> Result<()> {
    ensure!(
        (5..=600).contains(&startup_seconds),
        "startup timeout must be 5..600 seconds"
    );
    serving.validate()?;
    let (backend, evidence) = backend.preflight().await?;
    let profile = memory_profile
        .prepare(&evidence, gguf::model_total_bytes(&backend.model)?)
        .await?;
    // The working-set cap is enforced by the containment below, not by a flag.
    let host_ram_cap_mib = serving.host_ram_cap_mib;
    // KS serving flags are verified against the probed --help, like the profile.
    let serving = serving.prepare(&evidence["backend"]["capabilities"])?;
    let config = Config::new(listen, &format!("http://127.0.0.1:{}", backend.port))?;

    let listener = TcpListener::bind(config.listen)
        .await
        .context("Twarok listener port unavailable")?;
    // Refuse to adopt an existing listener or another application's model service.
    let reservation = std::net::TcpListener::bind(("127.0.0.1", backend.port))
        .context("native backend port is already occupied")?;

    let mut command = Command::new(&backend.server);
    configure_child_command(&mut command);
    command
        .args(backend.arguments_for_profile(memory_profile)?)
        .args(&profile.args)
        .envs(profile.env.iter().map(|(key, value)| (key, value)))
        .args(&serving.args)
        .envs(
            serving
                .env
                .iter()
                .map(|(key, value)| (*key, value.as_str())),
        );
    drop(reservation);
    let mut child = command
        .spawn()
        .context("failed to start native inference backend")?;
    let containment = match contain_child(&child, host_ram_cap_mib) {
        Ok(guard) => guard,
        Err(error) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(error);
        }
    };

    let ready = monitored_ready(
        wait_ready(&mut child, backend.port, startup_seconds),
        watch_owned_moe_memory(),
        memory_profile.native_moe_cache(),
    )
    .await;
    if let Err(error) = ready {
        let _ = child.start_kill();
        let _ = child.wait().await;
        drop(containment);
        return Err(error);
    }

    println!(
        "Twarok serving on {} with a managed local backend",
        config.listen
    );
    if !serving.receipt.is_null() {
        println!("{}", serving.receipt);
    }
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
    drop(containment);
    Ok(())
}
