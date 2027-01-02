#!/usr/bin/env python3
import subprocess, os
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

for b in ["build-hip-rpc-dual", "build-hip-mgr"]:
    d = f"~/src/llama.cpp/{b}/bin"
    print(f"=== {b} ===")
    print(sh(f"ls {d} | grep -c . ; ls {d}/llama-quantize {d}/llama-cli "
             f"{d}/llama-perplexity {d}/ggml-rpc-server 2>&1"))
    print(sh(f"file {d}/llama-quantize 2>&1 | head -1"))
    print(sh(f"LD_LIBRARY_PATH={d} {d}/llama-quantize --help 2>&1 | head -2"))
print("=== done ===")
