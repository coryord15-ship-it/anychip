#!/usr/bin/env python3
"""Survey A2c: finish dep chain (pyyaml, then whatever surfaces) and convert."""
import os, subprocess, time
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/a2"
GGUF_F16 = f"{D}/Qwen2.5-3B-Instruct-F16.gguf"
PY = f"{HOME}/torch1201-venv/bin/python"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=1800):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

for pkg in ["pyyaml", "transformers", "tokenizers", "sentencepiece", "protobuf"]:
    rc, o = run(f"{PY} -m pip install {pkg} 2>&1 | tail -1", timeout=600)
    out(f"pip {pkg}: {o.strip()[-200:]}")
    rc, o = run(f"cd {HOME}/src/llama.cpp && {PY} convert_hf_to_gguf.py /mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct --outfile {GGUF_F16} --outtype f16 2>&1 | tail -4", timeout=1800)
    out(o[-1000:])
    if os.path.exists(GGUF_F16):
        out("CONVERTED OK")
        break
out("F16 exists: " + str(os.path.exists(GGUF_F16)))
rc, o = run(f"ls -la {D}/ 2>/dev/null")
out(o)
out("A2C DONE")
