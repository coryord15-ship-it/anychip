#!/usr/bin/env python3
"""Crash hunt, round 3: check whether my msgpack repack bloated the
.dat files (stock vs side sizes), grep dmesg for OOM kills, and
rebuild screen2 with the full compiler output visible.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"
STOCK = "/opt/rocm/lib/hipblaslt/library"
BIAS = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat"
HOME = "TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat"

def run(cmd, timeout=900, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print(run(f"ls -la {STOCK}/{BIAS} {SIDE}/{BIAS} {STOCK}/{HOME} {SIDE}/{HOME}"), flush=True)
print(run("sudo -n dmesg 2>/dev/null | grep -iE 'killed process|out of memory|oom' | tail -5"), flush=True)
print(run("hipcc -O2 -o screen2 screen2.cpp -lhipblaslt 2>&1 | grep -v warning | head -15; ls -la screen2 2>/dev/null"), flush=True)
print("OVER_SCREEN2", run("timeout 1500 ./screen2 > s2_over.txt 2>&1; echo rc=$?; grep -E 'SIZE|RESULT|SCREEN_ALL_DONE|ERR' s2_over.txt | tail -6", 1600,
                          extra_env={"HIPBLASLT_TENSILE_LIBPATH": SIDE}), flush=True)
print("DONE_CRASH_HUNT3", flush=True)
