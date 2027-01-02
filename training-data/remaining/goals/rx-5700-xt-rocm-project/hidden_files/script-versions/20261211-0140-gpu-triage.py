#!/usr/bin/env python3
"""GPU triage: the surgery proof's four screen runs all hung at 600 s,
including plain stock runs that took ~2 min all evening. Find what
is holding the GPU, clear leftovers, and run a short canary.
No reboot in this job — diagnostics and cleanup only.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"

def run(cmd, timeout=300, cwd=WORK):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print(run("ps aux | grep -E 'screen1201|verify1201|ref5700|llama|bench' | grep -v grep"), flush=True)
print(run("rocm-smi 2>&1 | head -30"), flush=True)
print(run("rocm-smi --showpids 2>&1 | head -15"), flush=True)
print(run("pkill -9 -f screen1201; pkill -9 -f verify1201; sleep 2; ps aux | grep -E 'screen1201|verify1201' | grep -v grep | wc -l"), flush=True)
print(run("timeout 150 ./screen1201 128 2048 2048 2>&1 | grep -E 'SIZE|RESULT' | head -2; echo canary_rc=$?", 200), flush=True)
print("DONE_GPU_TRIAGE", flush=True)
