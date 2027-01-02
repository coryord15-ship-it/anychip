#!/usr/bin/env python3
"""Survey A2: ggml incumbent leg on gfx1201. Find or build Qwen2.5-3B GGUFs
(F16 + Q8_0), llama-bench pp/tg on build-hip1201 (9070 XT), TENSILE_AUTO_GSU_ALGO=1.
Greedy-text sanity via a gfx1201-capable llama-cli only if one names the 9070."""
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/a2"
os.makedirs(D, exist_ok=True)
GGUF_F16 = f"{D}/Qwen2.5-3B-Instruct-F16.gguf"
GGUF_Q80 = f"{D}/Qwen2.5-3B-Instruct-Q8_0.gguf"
BENCH = f"{HOME}/src/llama.cpp/build-hip1201/bin/llama-bench"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=1200, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

hb("search existing ggufs")
rc, o = run("find /mnt/nvme-stage ~ -name '*2.5-3B*.gguf' 2>/dev/null | head; ls /mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct/")
out(o)

if not os.path.exists(GGUF_F16):
    hb("converting HF -> GGUF F16")
    for py in [f"{HOME}/venv-torch-build/bin/python", f"{HOME}/torch1201-venv/bin/python", "/usr/bin/python3"]:
        rc, o = run(f"{py} -c \"import numpy, torch, safetensors; print('deps ok', torch.__version__)\" 2>&1 | tail -1")
        out(f"{py}: {o.strip()}")
        if "deps ok" in o:
            rc, o = run(f"cd {HOME}/src/llama.cpp && {py} convert_hf_to_gguf.py /mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct --outfile {GGUF_F16} --outtype f16 2>&1 | tail -5", timeout=1800)
            out(o[-1200:])
            break
    out("F16 exists: " + str(os.path.exists(GGUF_F16)))
else:
    out("F16 gguf already present")

if os.path.exists(GGUF_F16) and not os.path.exists(GGUF_Q80):
    hb("quantize -> Q8_0")
    for q in [f"{HOME}/src/llama.cpp/build-hip-mgr/bin/llama-quantize",
              f"{HOME}/src/llama.cpp/build-hip-gfx1010/bin/llama-quantize",
              f"{HOME}/src/llama.cpp/build-vulkan/bin/llama-quantize"]:
        if os.path.exists(q):
            rc, o = run(f"{q} {GGUF_F16} {GGUF_Q80} Q8_0 2>&1 | tail -4", timeout=1200)
            out(f"quantize via {q}: rc={rc}")
            out(o[-800:])
            if os.path.exists(GGUF_Q80):
                break
    out("Q8_0 exists: " + str(os.path.exists(GGUF_Q80)))

rc, o = run(f"ls -la {D}/")
out(o)

ENV = {"TENSILE_AUTO_GSU_ALGO": "1"}
for name, gg in [("F16", GGUF_F16), ("Q8_0", GGUF_Q80)]:
    if not os.path.exists(gg):
        out(f"BENCH {name}: MISSING FILE"); continue
    hb(f"llama-bench {name}")
    rc, o = run(f"{BENCH} -m {gg} -p 512 -n 128 -ngl 99 -r 3 2>&1 | tail -12", timeout=1800, env=ENV)
    out(f"--- {name} rc={rc}")
    out(o[-2500:])

hb("cli sanity probe (gfx1010-build cli would target the 5700 - skip unless 1201-capable)")
for cli in [f"{HOME}/src/llama.cpp/build-hip-mgr/bin/llama-cli",
            f"{HOME}/src/llama.cpp/build-hip-rpc-dual/bin/llama-cli"]:
    if os.path.exists(cli) and os.path.exists(GGUF_Q80):
        rc, o = run(f"{cli} -m {GGUF_Q80} -p 'The capital of France is' -n 16 -ngl 99 --temp 0 -no-cnv 2>&1 | grep -i -E 'device|9070|5700|gfx' | head -6", timeout=600, env=ENV)
        out(f"{cli} device lines:")
        out(o[-900:])
        if "9070" in o:
            rc, o = run(f"{cli} -m {GGUF_Q80} -p 'The capital of France is' -n 24 -ngl 99 --temp 0 -no-cnv 2>&1 | tail -4", timeout=600, env=ENV)
            out("Q8_0 greedy: " + o[-500:])
            rc, o = run(f"{cli} -m {GGUF_F16} -p 'The capital of France is' -n 24 -ngl 99 --temp 0 -no-cnv 2>&1 | tail -4", timeout=600, env=ENV)
            out("F16 greedy: " + o[-500:])
            break
        else:
            out("cli did not name the 9070 - not used")
out("A2 DONE")
