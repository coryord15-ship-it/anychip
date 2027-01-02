#!/usr/bin/env python3
"""Survey C+D part 3 (spot check): --poll 0 vs 100 at the champion spill
config (the one spill-path knob CD1 didn't touch), interleaved, tg128."""
import os, re, subprocess
os.nice(10)
HOME = "~"
BENCH = f"{HOME}/src/llama.cpp/build-hip1201/bin/llama-bench"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=1800, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
ENV = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
def bench(tag, extra):
    rc, o = run(f"{BENCH} -m '{MODEL}' -p 512 -n 128 -ngl 99 -r 2 --n-cpu-moe 20 {extra} 2>&1 | grep -E 'tg128|rror' | head -3", timeout=1800, env=ENV)
    tg = re.findall(r"tg128 \|\s*([\d.]+)", o)
    out(f"[{tag}] tg={tg}")
    return float(tg[0]) if tg else None
res = {}
for rnd in range(2):
    for p in ["0", "50", "100"]:
        res.setdefault(f"poll{p}", []).append(bench(f"poll{p} r{rnd}", f"--poll {p}"))
out(f"RESULTS: {res}")
out("CD3 DONE")
