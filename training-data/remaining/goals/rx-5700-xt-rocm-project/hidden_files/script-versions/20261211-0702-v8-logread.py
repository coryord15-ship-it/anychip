#!/usr/bin/env python3
"""Read back the v8 client and server logs: where did the model
actually sit? Grep the load/offload/device lines.
"""
import subprocess

def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

W = "~/joe-link/gap-probe"
print("CLIENT_LOAD_LINES:")
print(run(f"grep -iE 'offload|vulkan|rpc|buffer|assigned|device|model size|n_layer' {W}/v8-client.log | head -30"), flush=True)
print("CLIENT_HEAD:")
print(run(f"head -c 1200 {W}/v8-client.log"), flush=True)
print("SERVER_LINES:")
print(run(f"grep -iE 'alloc|buffer|device|vulkan|listen|client' {W}/v8-rpcserver.log | head -15"), flush=True)
print("DONE_V8_LOGREAD", flush=True)
