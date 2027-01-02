#!/usr/bin/env python3
"""llama e2e, take 2: the gfx1201 llama-bench is built; the model
search missed. Find the 0.5B GGUF properly, then bench stock vs
override on the 9070 XT.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"
BENCH = "~/src/llama.cpp/build-hip1201/bin/llama-bench"

def run(cmd, timeout=600, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

found = run("find ~/.lmstudio/models ~ -iname '*.gguf' 2>/dev/null | grep -iE '0\\.5b|0\\.5-b' | head -5", 300)
print("gguf candidates:", found, flush=True)
MODEL = found.strip().split("\n")[0] if found.strip() else ""
if MODEL:
    for tag, extra in (("LLAMA_STOCK", None), ("LLAMA_OVERRIDE", {"HIPBLASLT_TENSILE_LIBPATH": SIDE})):
        out = run(f"HIP_VISIBLE_DEVICES=0 timeout 600 {BENCH} -m '{MODEL}' -ngl 99 -p 512 -n 128 2>&1 | grep -E 'pp512|tg128|error' | head -4", 700, extra_env=extra)
        print(tag, out, flush=True)
else:
    print("MODEL_STILL_NOT_FOUND", run("ls ~/.lmstudio/models/ggml-org/ 2>/dev/null; find ~/.lmstudio/models -maxdepth 3 -iname '*.gguf' 2>/dev/null | head -8", 300), flush=True)
print("DONE_LLAMA_E2E2", flush=True)
