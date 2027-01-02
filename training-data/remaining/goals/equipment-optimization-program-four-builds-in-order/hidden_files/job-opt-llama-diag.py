#!/usr/bin/env python3
import subprocess, os
os.environ.setdefault("OMP_NUM_THREADS","8")
def run(c, timeout=300, env=None):
    e=dict(os.environ)
    if env: e.update(env)
    r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
    print((r.stdout or "")+"~~STDERR~~"+(r.stderr or ""), flush=True)
run("ls $HOME/src/llama.cpp/build-hip-b8x2/bin/ | tr '\\n' ' '; echo; grep -n 'should_use_mmvq' -A25 $HOME/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu | head -40")
print("[done]", flush=True)
