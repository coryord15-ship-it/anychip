#!/usr/bin/env python3
"""Survey A2e retry: raw-output probe of build-hip-mgr llama-cli on the 9070
(previous probe grepped the raw output away). Greedy F16 vs Q8_0 text check."""
import os, subprocess
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/a2"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
ENV = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
cli = f"{HOME}/src/llama.cpp/build-hip-mgr/bin/llama-cli"
for name in ["Q8_0", "F16"]:
    rc, o = run(f"{cli} -m {D}/Qwen2.5-3B-Instruct-{name}.gguf -p 'The capital of France is' -n 24 -ngl 99 --temp 0 2>&1 | tail -30", timeout=600, env=ENV)
    out(f"== {name} rc={rc}")
    out(o[-900:])
out("A2E2 DONE")
