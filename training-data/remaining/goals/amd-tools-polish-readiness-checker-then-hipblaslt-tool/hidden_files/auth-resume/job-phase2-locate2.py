#!/usr/bin/env python3
import subprocess, os
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

for b in ["build-hip-rpc-dual", "build-hip-mgr", "build-hip1201"]:
    print(f"=== {b} ===")
    print(sh(f"ls ~/src/llama.cpp/{b}/bin/ 2>/dev/null | "
             "grep -E 'llama|ggml|rpc' | tr '\n' ' '"))
print("=== rpc server anywhere ===")
print(sh("find ~/src/llama.cpp -maxdepth 3 -name '*rpc*' "
         "2>/dev/null | head"))
print("=== quantize help (hip-mgr) ===")
print(sh("~/src/llama.cpp/build-hip-mgr/bin/llama-quantize "
         "--help 2>&1 | head -5"))
print("=== cli ngl auto? (rpc-dual) ===")
print(sh("~/src/llama.cpp/build-hip-rpc-dual/bin/llama-cli "
         "--help 2>&1 | grep -iE 'n-gpu-layers|n-cpu-moe|split-mode|"
         "tensor-split' | head -8"))
print("=== done ===")
