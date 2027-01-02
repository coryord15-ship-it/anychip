#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("D=$HOME/src/llama.cpp; git -C $D log --oneline -2; git -C $D rev-parse HEAD; git -C $D status --short | head -5; ls $D/ggml/src/ggml-hip/ | tr '\\n' ' '; echo; ls $HOME/survey/a2/; ls -lh $HOME/survey/a2/Qwen2.5-3B-Instruct-Q8_0.gguf")
print("[done]", flush=True)
