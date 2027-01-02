#!/usr/bin/env python3
"""Bypass step 4 proof, part 1 (no surgery yet): copy the stock
hipblaslt library dir to a side dir, point HIPBLASLT_TENSILE_LIBPATH
at the UNMODIFIED copy, and confirm the screen tool at 1024@2048
behaves exactly as stock (same default pick, ~same TF). If the copy
behaves identically, the override mechanism is proven safe to build on.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override"

def run(cmd, timeout=600, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run(f"du -sh /opt/rocm/lib/hipblaslt/library; mkdir -p {SIDE} && cp -r /opt/rocm/lib/hipblaslt/library {SIDE}/ && ls {SIDE}/library | wc -l && ls {SIDE}/library | grep -c gfx1201", 900)
print(out, flush=True)
rc, out = run("./screen1201 1024 2048 2048 2>&1 | grep -E 'SIZE|RESULT|TOP' | head -5", 600)
print("STOCK:", out, flush=True)
rc, out = run("./screen1201 1024 2048 2048 2>&1 | grep -E 'SIZE|RESULT|TOP' | head -5", 600,
              extra_env={"HIPBLASLT_TENSILE_LIBPATH": f"{SIDE}/library"})
print("SIDECOPY:", out, flush=True)
print("DONE_LIBPATH_SANITY", flush=True)
