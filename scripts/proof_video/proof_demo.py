#!/usr/bin/env python3
"""Live terminal proof demo: start each model's server, warm it up, stream one answer, show speed and memory.

Everything machine-specific (server binaries, model files, flags) comes from a JSON config,
see example_config.json. Run it in a full-screen terminal; record.sh wraps it with a screen
recorder. Writes a summary JSON with the measured numbers per act.

    python3 proof_demo.py my_config.json --summary summary.json [--acts name1,name2]
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

RESET, DIM = "\033[0m", "\033[2m"
CYAN, GREEN, YELLOW, MAGENTA, WHITE = "\033[1;36m", "\033[1;32m", "\033[1;33m", "\033[1;35m", "\033[1;37m"
RULE = "=" * 84


def banner(title, subtitle=""):
    sys.stdout.write("\033[2J\033[H")
    print(f"{CYAN}{RULE}{RESET}\n {WHITE}{title}{RESET}")
    if subtitle:
        print(f" {YELLOW}{subtitle}{RESET}")
    print(f"{CYAN}{RULE}{RESET}\n", flush=True)


GPU_MEMORY_CMD = None  # set from the config's "gpu_memory_cmd" (a shell command printing one line)


def gpu_memory():
    """Used/total GPU memory as text: the config's gpu_memory_cmd, else nvidia-smi, else 'n/a'."""
    try:
        if GPU_MEMORY_CMD:
            out = subprocess.run(GPU_MEMORY_CMD, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
        else:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
        return out.splitlines()[0] if out else "n/a"
    except (OSError, subprocess.SubprocessError):
        return "n/a"


def swap_mib():
    try:
        info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
        return (int(info["SwapTotal"].split()[0]) - int(info["SwapFree"].split()[0])) / 1024.0
    except (OSError, KeyError, ValueError):
        return 0.0


def server_command(act, cfg, port):
    """The server command line. An optional "launcher" (.bat/.cmd/.sh) sets up the environment
    (for example oneAPI for SYCL) and then runs the server with the arguments it is given."""
    cmd = [act["server"]] + act.get("args", []) + cfg.get("common_args", []) + ["--host", "127.0.0.1", "--port", str(port)]
    launcher = act.get("launcher")
    if not launcher:
        return cmd
    if os.name == "nt" and launcher.lower().endswith((".bat", ".cmd")):
        return ["cmd", "/c", launcher] + cmd
    return [launcher] + cmd


def stop_server(proc):
    """Stop the server and everything it started (a launcher's child would otherwise keep the port)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


class Tee:
    """Copy everything printed to a log file (Windows has no tee)."""
    def __init__(self, path):
        self.f, self.out = open(path, "w", encoding="utf-8"), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def wait_ready(base, proc, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, time.time() - t0
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                if r.status == 200:
                    return True, time.time() - t0
        except OSError:
            time.sleep(0.8)
    return False, time.time() - t0


def chat(base, prompt, max_tokens, kwargs, stream):
    """One greedy chat request. When streaming, prints reasoning dim and the answer normally."""
    body = {"model": "local", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.0, "stream": stream, "chat_template_kwargs": kwargs}
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, first, timings, text = time.time(), None, {}, []
    with urllib.request.urlopen(req, timeout=600) as resp:
        if not stream:
            timings = json.loads(resp.read()).get("timings", {})
        else:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                try:
                    obj = json.loads(line[6:])
                except ValueError:
                    continue
                timings = obj.get("timings") or timings
                delta = ((obj.get("choices") or [{}])[0].get("delta")) or {}
                for key, style in (("reasoning_content", DIM), ("content", "")):
                    tok = delta.get(key) or ""
                    if not tok:
                        continue
                    if first is None:
                        first = time.time() - t0
                    if key == "content" and not text and first is not None:
                        sys.stdout.write("\n")
                    if key == "content":
                        text.append(tok)
                    sys.stdout.write(style + tok + (RESET if style else ""))
                    sys.stdout.flush()
    wall = time.time() - t0
    return {"text": "".join(text).strip(), "wall_s": round(wall, 2), "ttft_s": round(first or wall, 2),
            "pp_tps": round(float(timings.get("prompt_per_second", 0.0)), 2),
            "dec_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
            "n_tok": int(timings.get("predicted_n", 0))}


def run_act(cfg, act):
    port = cfg.get("port", 8099)
    base = f"http://127.0.0.1:{port}"
    kwargs = act.get("chat_template_kwargs", cfg.get("chat_template_kwargs", {}))
    banner(act["title"], act.get("subtitle", ""))
    for badge in act.get("badges", []):
        print(f"  {GREEN}*{RESET} {badge}")
    print(f"\n{DIM}Starting the engine...{RESET}", flush=True)
    cmd = server_command(act, cfg, port)
    env = dict(os.environ, **{k: str(v) for k, v in act.get("env", {}).items()})
    swap0 = swap_mib()
    log = open(cfg.get("server_log", os.devnull), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        ok, load_s = wait_ready(base, proc, cfg.get("load_timeout_s", 300))
        if not ok:
            print(f"{YELLOW}The engine did not start.{RESET}")
            time.sleep(3)
            return None
        print(f"{GREEN}Ready in {load_s:.1f}s{RESET}  |  GPU memory: {CYAN}{gpu_memory()}{RESET}\n")
        warm = cfg.get("warmup")
        if warm:
            print(f"{DIM}Warm-up pass (like a real session)...{RESET}", flush=True)
            chat(base, warm["prompt"], warm.get("max_tokens", 200), kwargs, stream=False)
        print(f"\n{MAGENTA}Prompt:{RESET} {cfg['prompt']}\n")
        res = chat(base, cfg["prompt"], act.get("max_tokens", cfg.get("max_tokens", 400)), kwargs, stream=True)
        res.update(load_s=round(load_s, 1), vram=gpu_memory(), swap_delta_mib=round(max(0.0, swap_mib() - swap0), 1))
        print(f"\n\n{CYAN}{'-' * 84}{RESET}\n{GREEN}  Writing: {res['dec_tps']:.2f} tok/s{RESET}  |  "
              f"Reading: {res['pp_tps']:.1f} tok/s  |  First word: {res['ttft_s']:.2f}s\n{CYAN}{'-' * 84}{RESET}", flush=True)
        time.sleep(cfg.get("pause_s", 5))
        return res
    finally:
        stop_server(proc)
        log.close()
        time.sleep(1.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--summary", default="proof_summary.json")
    ap.add_argument("--acts", default="", help="comma-separated act names to run (default: all)")
    ap.add_argument("--log", default="", help="also write the console to this file")
    a = ap.parse_args()
    if os.name == "nt":
        os.system("")  # turn on ANSI colours in older Windows consoles
    if a.log:
        sys.stdout = Tee(a.log)
    cfg = json.load(open(a.config, encoding="utf-8"))
    global GPU_MEMORY_CMD
    GPU_MEMORY_CMD = cfg.get("gpu_memory_cmd")
    wanted = [x for x in a.acts.split(",") if x]
    acts = [act for act in cfg["acts"] if not wanted or act["name"] in wanted]
    banner(cfg.get("title", "LIVE PROOF"), cfg.get("subtitle", ""))
    for line in cfg.get("intro_lines", []):
        print(f"  {line}")
    time.sleep(cfg.get("intro_s", 5))
    results = {act["name"]: run_act(cfg, act) for act in acts}
    banner("SUMMARY", cfg.get("summary_subtitle", "same prompt, same machine"))
    for name, r in results.items():
        if r:
            print(f"  {GREEN}{name:20s}{RESET} writing {r['dec_tps']:6.2f} tok/s | reading {r['pp_tps']:6.1f} tok/s"
                  f" | load {r['load_s']:5.1f} s | GPU {r['vram']}")
        else:
            print(f"  {YELLOW}{name:20s} did not start{RESET}")
    with open(a.summary, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    time.sleep(cfg.get("outro_s", 8))


if __name__ == "__main__":
    main()
