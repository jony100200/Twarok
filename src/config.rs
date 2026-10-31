use anyhow::{ensure, Context, Result};
use reqwest::Url;
use std::net::SocketAddr;

#[derive(Debug, Clone)]
pub struct Config {
    pub listen: SocketAddr,
    pub upstream: Url,
}

impl Config {
    pub fn new(listen: SocketAddr, upstream: &str) -> Result<Self> {
        ensure!(listen.ip().is_loopback(), "Twarok must bind to loopback");
        ensure!(listen.port() != 0, "listener port must be non-zero");

        let upstream = Url::parse(upstream).context("invalid upstream URL")?;
        ensure!(upstream.scheme() == "http", "upstream must use local HTTP");
        ensure!(
            matches!(upstream.host_str(), Some("127.0.0.1" | "::1" | "[::1]")),
            "upstream must be a numeric loopback address"
        );
        ensure!(
            upstream.path() == "/"
                && upstream.query().is_none()
                && upstream.fragment().is_none()
                && upstream.username().is_empty()
                && upstream.password().is_none(),
            "upstream must be a base URL without credentials, path or query"
        );
        let port = upstream
            .port_or_known_default()
            .context("upstream port is missing")?;
        ensure!(port != 0, "upstream port must be non-zero");
        ensure!(
            port != listen.port(),
            "upstream and listener ports must differ"
        );
        Ok(Self { listen, upstream })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(upstream: &str) -> Result<Config> {
        Config::new("127.0.0.1:8098".parse().unwrap(), upstream)
    }

    #[test]
    fn only_loopback_and_distinct_ports_are_allowed() {
        assert!(config("http://127.0.0.1:8080").is_ok());
        assert!(config("http://192.168.1.2:8080").is_err());
        assert!(config("http://example.com:8080").is_err());
        assert!(config("http://127.0.0.1:8098").is_err());
        assert!(config("https://127.0.0.1:8080").is_err());
        assert!(config("http://127.0.0.1:8080/v1").is_err());
        assert!(config("http://user:secret@127.0.0.1:8080").is_err());
        assert!(Config::new("0.0.0.0:8098".parse().unwrap(), "http://127.0.0.1:8080").is_err());
    }
}
