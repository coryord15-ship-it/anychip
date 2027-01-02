#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("sed -n '1587,1720p' $HOME/src/llama.cpp/ggml/src/ggml-cuda/mmvq.cu")
print("[done]", flush=True)
