#!/usr/bin/env python3
"""Survey A2d: quantize Q8_0 + llama-bench F16 vs Q8_0 on build-hip1201."""
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/a2"
GGUF_F16 = f"{D}/Qwen2.5-3B-Instruct-F16.gguf"
GGUF_Q80 = f"{D}/Qwen2.5-3B-Instruct-Q8_0.gguf"
BENCH = f"{HOME}/src/llama.cpp/build-hip1201/bin/llama-bench"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=1800, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

if not os.path.exists(GGUF_Q80):
    hb("quantize")
    for q in [f"{HOME}/src/llama.cpp/build-hip-mgr/bin/llama-quantize",
              f"{HOME}/src/llama.cpp/build-hip-gfx1010/bin/llama-quantize",
              f"{HOME}/src/llama.cpp/build-vulkan/bin/llama-quantize"]:
        if os.path.exists(q):
            rc, o = run(f"{q} {GGUF_F16} {GGUF_Q80} Q8_0 2>&1 | tail -3", timeout=1200)
            out(f"via {q} rc={rc}: " + o[-400:])
            if os.path.exists(GGUF_Q80): break
out("Q8_0 exists: " + str(os.path.exists(GGUF_Q80)))
rc, o = run(f"ls -la {D}/")
out(o)

ENV = {"TENSILE_AUTO_GSU_ALGO": "1"}
for name, gg in [("F16", GGUF_F16), ("Q8_0", GGUF_Q80)]:
    if not os.path.exists(gg):
        out(f"BENCH {name}: MISSING"); continue
    hb(f"llama-bench {name}")
    rc, o = run(f"{BENCH} -m {gg} -p 512 -n 128 -ngl 99 -r 3 2>&1 | grep -v '^$' | tail -10", timeout=1800, env=ENV)
    out(f"--- {name} rc={rc}")
    out(o[-2200:])
out("A2D DONE")
