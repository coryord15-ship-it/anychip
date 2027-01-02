#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("cat $HOME/src/llama.cpp/ggml/src/ggml-hip/CMakeLists.txt | head -60; echo ===; ls $HOME/src/llama.cpp/ggml/src/ggml-cuda/ | head -50")
print("[done]", flush=True)
