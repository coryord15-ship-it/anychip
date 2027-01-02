#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("$HOME/src/llama.cpp/build-hip-b8x2/bin/llama-completion --help 2>&1 | grep -inE 'cnv|conversation|chat|template' | head -20")
print("[done]", flush=True)
