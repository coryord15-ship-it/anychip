#!/usr/bin/env python3
"""Read-only diagnosis: why did the expert-seat server crash
at load? Pull the informative lines out of its log: device /
buffer-type listing, override handling, and the first error
or assert before the backtrace."""
import subprocess

LOG = "~/joe-link/gap-probe/qwen4-server-igpuseat.log"

def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

print("LOG_SIZE: " + run(f"wc -l {LOG}"), flush=True)
print("DEVICES: " + run(f"grep -iE 'ROCm[0-9]|device|buft|buffer type' {LOG} | head -12").replace("\n", " | ")[:900], flush=True)
print("OVERRIDE: " + run(f"grep -iE 'override|tensor' {LOG} | head -8").replace("\n", " | ")[:700], flush=True)
print("FIRST_ERROR: " + run(f"grep -n -iE 'error|assert|fail|segfault|signal|abort' {LOG} | head -8").replace("\n", " | ")[:700], flush=True)
print("HEAD_OF_CRASH: " + run(f"grep -n 'backtrace' {LOG} | head -2").replace("\n", " | "), flush=True)
print("CONTEXT: " + run(f"sed -n '1,200p' {LOG} | grep -v '^\\s*$' | tail -25").replace("\n", " | ")[:1200], flush=True)
print("DONE_LOGREAD", flush=True)
