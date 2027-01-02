#!/usr/bin/env python3
"""Proof pass 2: same as proof-tool but the heuristic request asks
for 1024 results (exactly like the screen tool) and timing runs 200
reps so clocks rise. Stock vs override at 1024@2048 + control.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"

def run(cmd, timeout=600, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print(run("sed -i 's/std::vector<hipblasLtMatmulHeuristicResult_t> res(8);/std::vector<hipblasLtMatmulHeuristicResult_t> res(1024);/; s/pref, 8, res.data()/pref, 1024, res.data()/; s/const int REPS = 30;/const int REPS = 200;/' proof.cpp && hipcc -O2 -o proof1201b proof.cpp -lhipblaslt 2>&1 | head -5; ls -la proof1201b"), flush=True)
for tag, args, extra in (
    ("STOCK_1024", "1024 2048 2048", None),
    ("OVERRIDE_1024", "1024 2048 2048", {"HIPBLASLT_TENSILE_LIBPATH": SIDE}),
    ("CTRL_STOCK", "2048 4096 4096", None),
    ("CTRL_OVERRIDE", "2048 4096 4096", {"HIPBLASLT_TENSILE_LIBPATH": SIDE}),
):
    print(tag, run(f"timeout 300 ./proof1201b {args} 2>&1 | grep -E 'PROOF|ERR'", 400, extra_env=extra), flush=True)
print("DONE_PROOF2", flush=True)
