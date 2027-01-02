#!/usr/bin/env python3
"""Did the Qwen4 ROCm server die? Process state, health, and
the last lines of both server logs."""
import subprocess

def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

W = "~/joe-link/gap-probe"
print("PROCS:", run("pgrep -a -x llama-server | head -2; pgrep -a -x ggml-rpc-server | head -2; echo ---; ps aux | grep -E 'llama|rpc' | grep -v grep | head -4", 30), flush=True)
print("HEALTH:", run("curl -s --max-time 5 http://127.0.0.1:8080/health; curl -s --max-time 5 http://127.0.0.1:8080/slots | head -c 300", 30), flush=True)
print("SERVER_LOG_TAIL: " + run(f"tail -15 {W}/qwen4-server-hip.log", 30).replace("\n", " | ")[:1200], flush=True)
print("RPC_LOG_TAIL: " + run(f"tail -8 {W}/qwen4-rpc-hip.log", 30).replace("\n", " | ")[:700], flush=True)
print("DMESG: " + run("sudo -n dmesg 2>/dev/null | tail -5", 30).replace("\n", " | ")[:500], flush=True)
print("VRAM: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30).replace("\n", " | "), flush=True)
print("DONE_CHECK", flush=True)
