#!/usr/bin/env python3
"""Survey A2 retry: build-hip1201 llama-bench segfaulted in A2d right after
device enumeration (both F16 and Q8_0). Retry with HIP_VISIBLE_DEVICES=0
(single-device init), then fall back to other builds' bench binaries.
Whichever bench runs must name the RX 9070 XT."""
import os, subprocess
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/a2"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
BASE = {"TENSILE_AUTO_GSU_ALGO": "1"}
MODELS = ["F16", "Q8_0"]
def bench(binp, name, extra_env):
    env = dict(BASE); env.update(extra_env)
    for m in MODELS:
        rc, o = run(f"{binp} -m {D}/Qwen2.5-3B-Instruct-{m}.gguf -p 512 -n 128 -ngl 99 -r 3 2>&1 | tail -8", timeout=900, env=env)
        seg = "Segmentation fault" in o or "core dumped" in o
        named = "9070" in o
        out(f"[{name}] {m}: segfault={seg} names9070={named}")
        out(o[-1100:])
        if seg:
            return False
    return True

out("== attempt 1: build-hip1201 bench, HIP_VISIBLE_DEVICES=0")
ok = bench(f"{HOME}/src/llama.cpp/build-hip1201/bin/llama-bench", "hip1201-masked", {"HIP_VISIBLE_DEVICES": "0"})
if not ok:
    out("== attempt 2: other builds' llama-bench (masked to device 0)")
    for b in ["build-hip-mgr", "build-vulkan", "build-hip-gfx1010", "build-hip-rpc-dual", "build-hip-triple"]:
        p = f"{HOME}/src/llama.cpp/{b}/bin/llama-bench"
        if not os.path.exists(p):
            out(f"{b}: no llama-bench"); continue
        if bench(p, b, {"HIP_VISIBLE_DEVICES": "0"}):
            out(f"BENCH OK via {b}"); break
    else:
        out("ALL BENCH ATTEMPTS FAILED")
out("A2-BENCH2 DONE")
