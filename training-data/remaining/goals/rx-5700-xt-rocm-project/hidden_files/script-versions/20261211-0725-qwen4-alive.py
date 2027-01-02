#!/usr/bin/env python3
"""Confirm the Qwen4 server survived the loader job's exit, and
that it actually generates. One tiny completion, then VRAM."""
import subprocess

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

print("HEALTH:", run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30), flush=True)
print("PROCS:", run("pgrep -a -x llama-server | head -1; pgrep -a -x ggml-rpc-server | head -1", 30), flush=True)
print("CHAT:", run("curl -s --max-time 240 http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' "
                   "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? One word.\"}],"
                   "\"max_tokens\":16,\"temperature\":0}' | head -c 600", 260), flush=True)
print("VRAM: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30).replace("\n", " | "), flush=True)
print("DONE_ALIVE", flush=True)
