#!/usr/bin/env python3
"""Crash hunt, round 2: single-GEMM candidate runs survive at
6656@4096 under the override, so test the sweep's own code path:
screen2 = screen.cpp with the shape list cut to 6528/6656/6784
@4096, run under the override. Plus dmesg for the two death times.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"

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

print(run("sudo -n dmesg 2>/dev/null | grep -iE 'screen1201|segfault' | tail -8"), flush=True)

build = r'''
src = open("screen.cpp").read()
old = """    for(int nk = 0; nk < 2; nk++){
        int NK = nk == 0 ? 2048 : 4096;
        for(int M = 128; M <= 8192; M += 128) shapes.push_back({M, NK, NK});
    }"""
new = """    shapes.push_back({6528, 4096, 4096});
    shapes.push_back({6656, 4096, 4096});
    shapes.push_back({6784, 4096, 4096});"""
assert old in src, "loop block not found"
open("screen2.cpp", "w").write(src.replace(old, new))
print("screen2.cpp written")
'''
with open(os.path.join(WORK, "mk_screen2.py"), "w") as f:
    f.write(build)
print(run("python3 mk_screen2.py && hipcc -O2 -o screen2 screen2.cpp -lhipblaslt 2>&1 | head -5; ls -la screen2"), flush=True)
print("OVER_SCREEN2", run("timeout 1500 ./screen2 > s2_over.txt 2>&1; echo rc=$?; grep -E 'SIZE|RESULT|SCREEN_ALL_DONE|ERR' s2_over.txt | tail -6", 1600,
                          extra_env={"HIPBLASLT_TENSILE_LIBPATH": SIDE}), flush=True)
print("DONE_CRASH_HUNT2", flush=True)
