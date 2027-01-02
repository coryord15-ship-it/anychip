#!/usr/bin/env python3
"""Fetch Q-tip's DLSS answer (full) + first chunk of its
reasoning, check for a Dropbox sync folder on this box, and
read the current server log's per-device buffer/offload lines
so the more-layers reload can aim the split correctly."""
import subprocess

def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

W = "~/joe-link/gap-probe"
print("ANSWER_FULL_BEGIN", flush=True)
print(run(f"cat {W}/qtip-dlss-answer.txt", 30), flush=True)
print("ANSWER_FULL_END", flush=True)
print("SYNC_CHECK: " + run("ls -d ~/Dropbox ~/dropbox 2>/dev/null; ls ~/joe-link | head -5", 30).replace("\n", " | "), flush=True)
print("SPLITLOG: " + run(f"grep -iE 'buffer size|offload|tensor|split|assigned|RPC[0-9]|kv cache' {W}/qwen4-server-hip.log | head -25", 30).replace("\n", " | ")[:1800], flush=True)
print("DONE_FETCH", flush=True)
