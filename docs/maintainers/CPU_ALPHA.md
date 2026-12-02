# Twarok v0.1.0-alpha — Windows CPU quickstart

**Release channel:** experimental Windows x64 / AVX2 CPU preview. This is a **release preparation document**, not a claim that a public download already exists.

Twarok runs a GGUF model in a bundled native llama.cpp engine and exposes an OpenAI-compatible local API through its Rust host. GPU/Vulkan/SYCL/CUDA, Linux, high-performance MoE cache results and 35B speed claims are **not part of this CPU alpha**.

## Proven on the development Windows PC

- The Windows app-local ZIP passes manifest/archive verification (14 files), static direct import analysis and model-free startup.
- Four Microsoft Visual C++ / OpenMP runtime DLLs resolve from the extracted `bin` directory on the developer machine.
- A Qwen3.5-2B Q4_K_M GGUF (~1.27 GB) loaded on CPU and generated verified, correct first tokens via `release-first-run`; the native process was cleaned up.
- The **same extracted R3E16 ZIP** also passed the user-facing `twarok run --backend cpu` path: `/v1/models` answered, and `/v1/chat/completions` returned visible text and `finish_reason=stop` with a 128-token cap and thinking disabled. It used localhost ports separate from other workers, then stopped owned processes.

This **does not** establish clean Windows OS portability, older CPUs, all GGUF model families, long-running reliability or a throughput speedup.

## What you need

Windows 64-bit with AVX2-capable CPU, enough available RAM for your GGUF and its context/KV allocations, your **own** GGUF file, and the verified Windows CPU archive after publication. The model is a separate download.

There is **no Rust, Python, CUDA or other GPU toolkit requirement** to run the prebuilt ZIP. The archive bundles the exact four MSVC/OpenMP runtime DLLs needed by its direct imports. Only the development Windows installation has been tested so far.

## Install and start

1. Download the Windows CPU ZIP **after the official release is published**. Verify its SHA-256 against the value listed on that release's asset/checksum file. Do not use hashes from an older candidate after a rebuild.
2. Unzip it into a new directory. Keep all files under `bin` together.
3. Place a small compatible GGUF in a `models` folder beside `bin` (or adjust the example to your own path). On an AVX2 desktop, a 1–2B Q4 model is a sensible first test. Monitor memory and avoid loading a second model if another runtime occupies your RAM.
4. In PowerShell, with the extracted directory as the current directory, run:

```powershell
$gguf = '.\models\your-small-model.gguf'
.\bin\twarok.exe doctor --server .\bin\llama-server.exe --model $gguf
.\bin\twarok.exe run --backend cpu --server .\bin\llama-server.exe --context-size 2048 $gguf
```

The second command stays running, serving locally on port `8098` by default. If a port is occupied, stop the command and specify non-conflicting `--listen` and `--backend-port` values; never take over an externally owned service.

In **another** PowerShell window, list the model and request a short response:

```powershell
$endpoint = 'http://127.0.0.1:8098'
$models = Invoke-RestMethod "$endpoint/v1/models"
$modelId = $models.data[0].id
$payload = @{
  model = $modelId
  messages = @(@{ role = 'user'; content = 'Reply with one word: ready' })
  max_tokens = 128
  temperature = 0
  chat_template_kwargs = @{ enable_thinking = $false }
} | ConvertTo-Json -Depth 6
$answer = Invoke-RestMethod "$endpoint/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $payload
$answer.choices[0].message.content
```

Stop the serving window with `Ctrl+C`. Avoid binding to public network interfaces for an early alpha.

## Verify the ZIP separately

The file name planned for the first Windows CPU alpha is `twarok-0.1.0-windows-x86_64.zip` (CPU only). It must be the **published SHA-pinned asset**, not an arbitrarily renamed GPU build.

The repository also has `scripts/windows_cpu_alpha_acceptance.ps1`, which verifies a ZIP hash, AVX2, app-local DLL imports, and model-free startup without installing Rust or Python. Executing a model requires `-ExecuteModel` and an explicit GGUF. A Windows Sandbox preparation helper is provided, but no clean-guest PASS has been established as of this preparation.

## Known limitations — experimental alpha

- **Tested platform:** developer Windows 11 x64 AVX2 only. A separate clean-Windows test is pending; the bundled CRT/OpenMP DLLs reduce prerequisites but cannot guarantee transitive OS compatibility.
- **Model support:** the concrete accepted release inference test used a 2B Qwen GGUF. Other architectures and sizes may behave differently; report the model architecture and redacted receipt on failure.
- **CPU only:** no positive GPU offload is expected or supported in this ZIP. GPU artifacts are separate release milestones.
- **Performance:** correct token generation and API serving have been observed. No general claim of faster decode than stock llama.cpp is made for this CPU alpha.
- **Stability:** a short startup and one completion do not prove a 24-hour workload, concurrent request loads, or complete memory-exhaustion handling.
- **Source/release identity:** release tag, final source revision and actual published SHA-256 must be recorded together. Internal development ZIP hashes may differ from the final asset.

## Feedback and troubleshooting

If it fails: note Windows version, CPU AVX2 support, GGUF architecture/size, the ZIP SHA-256, `doctor` verdict, and whether the service reaches `/v1/models`. Remove model paths, credentials, prompts and other personal information from reports. First verify that all `bin` files were extracted together and that the archive checksum matches.

For implementation history, see [RELEASE.md](RELEASE.md) and [REFERENCE.md](../REFERENCE.md).
