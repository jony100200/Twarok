# Proof video

This records a live terminal demo. Each model starts on the engine, warms up, and answers one prompt while you watch. Its writing speed, reading speed, time to first word and GPU memory are shown on screen and saved to `summary.json`.

```
cp example_config.json ~/.config/twarok/proof_video/my_models.json   # fill in your binaries and models
scripts/proof_video/record.sh ~/.config/twarok/proof_video/my_models.json ~/Videos/proof-$(date +%Y%m%d-%H%M)
```

- **Config:** keep your real config outside the repo, because it holds your machine's paths.
- **Demo only:** `proof_demo.py <config>` runs the demo without recording.
- **Selected acts:** `record.sh ... act1,act2` records only those acts.
- **Requirements:** Linux with X11, ffmpeg, and gnome-terminal or xterm.
- **Busy GPU:** if other jobs use the GPU, stop them with the `PROOF_BEFORE` and `PROOF_AFTER` hooks so the measurement is fair.

## Getting honest numbers (learned the hard way)
- **Use the GPU video encoder.** On a 4-core CPU, x264 slowed a model that keeps experts in RAM from 49 to 37 tok/s. `record.sh` picks `h264_nvenc` when it exists.
- **Leave GPU memory for the encoder.** NVENC takes about 300 MB. A model that fills the card needs `--fit-target 512` or more, or the fit moves layers off the GPU: one model fell from 45 to 26 tok/s.
- **Warm up for real.** A model with experts in RAM needs one pass of about 200 tokens to fill its GPU expert cache. A 24-token warm-up showed 35 tok/s against 50–67 warm.
- **Thinking off:** use `chat_template_kwargs` `{"enable_thinking": false, "reasoning_effort": "none"}` with `max_tokens` ≥ 400. Some models still write a short reasoning first, and the demo shows it dimmed.
  - Do not use `thinking_budget_tokens: 0`. On longer prompts some models loop empty thinking blocks until `max_tokens`.
- **Keep the machine quiet:** no downloads or builds during a take. Check `summary.json` against earlier numbers before publishing.
