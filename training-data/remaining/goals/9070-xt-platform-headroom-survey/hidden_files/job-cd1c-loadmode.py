#!/usr/bin/env python3
"""Survey C+D part 1c: the staging variable at the llama.cpp level — CD1b
found this build has no --no-mmap; loading is -lm/--load-mode
<auto|none|mmap|mlock|mmap+mlock|dio>. Interleaved tg128 at the champion
spill config (--n-cpu-moe 20): mmap vs none vs mlock vs dio, 2 rounds."""
import os, re, subprocess, time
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
    out(f"[hb] bench {tag} starting")
    rc, o = run(f"{BENCH} -m '{MODEL}' -p 512 -n 128 -ngl 99 -r 2 --n-cpu-moe 20 {extra} 2>&1 | grep -E 'tg128|rror' | head -3", timeout=1800, env=ENV)
    tg = re.findall(r"tg128 \|\s*([\d.]+)", o)
    out(f"[{tag}] tg={tg}")
    if not tg: out(o[-300:])
    return float(tg[0]) if tg else None
res = {}
for rnd in range(2):
    for mode in ["mmap", "none", "mlock", "dio"]:
        v = bench(f"{mode} r{rnd}", f"--load-mode {mode}")
        res.setdefault(mode, []).append(v)
out(f"RESULTS: {res}")
out("CD1C DONE")
