# Security

Twarok runs a local inference server and an HTTP gateway on your machine. The gateway binds to loopback by default and is meant for your own tools; exposing it beyond a trusted network is your decision and your firewall's job.

## What Twarok does and does not do

- It launches only the native `llama-server` you point it at, as a child it owns, and stops it when it exits.
- It never downloads models, never contacts the network on its own, and never writes outside its working and state directories.
- Release bundles contain the Rust host, the native engine and, for the SYCL variant, the vendor runtime libraries the engine imports. Every file is listed in `MANIFEST.json` with its SHA-256; `package_release.py verify` checks the archive against it. The manifest attests integrity, not provenance: build receipts for a release are published with it.
- Request admission is bounded (concurrency, body size, idle streams). There is no authentication layer; use the controller-bound grant or your own reverse proxy if you need one.

## Reporting a vulnerability

Open a private security advisory on the repository, or contact the maintainer through the profile listed there. Include the version, the bundle name and hash, and steps to reproduce. You will get an acknowledgement within a few days and a fix or a workaround before any public note.

Please do not report the model's own behaviour (refusals, hallucinations, content) as a security issue; that is a model question, not a Twarok one.
