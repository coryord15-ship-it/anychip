#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("sed -n '1587,1645p' $HOME/src/llama.cpp/ggml/src/ggml-cuda/mmvq.cu; echo ===GGMLCUDA-DISPATCH===; sed -n '2230,2300p' $HOME/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu")
print("[done]", flush=True)
