#!/usr/bin/env python3
"""Warm-pass completion: for every shape the override sweep read
low or never reached, time the default pick stock vs override with
proof1201c and compare the SECOND (warm) timing. Also check dmesg
for why the sweep process died at shape 117.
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

print(run("sudo -n dmesg 2>/dev/null | grep -iE 'segfault|oom|killed process|screen1201' | tail -6"), flush=True)
shapes = [(128,2048),(640,2048),(896,2048),(1280,4096),(1920,2048),(2560,2048),
          (6656,4096),(6784,4096),(6912,4096),(7040,4096),(7168,4096),(7296,4096),
          (7424,4096),(7552,4096),(7680,4096),(7808,4096),(7936,4096),(8064,4096),(8192,4096),
          (7296,2048)]
seen = set()
for M, NK in shapes:
    if (M, NK) in seen:
        continue
    seen.add((M, NK))
    s = run(f"timeout 300 ./proof1201c {M} {NK} {NK} 2>&1 | grep -E 'PROOF3|ERR|Segmentation'", 400)
    o = run(f"timeout 300 ./proof1201c {M} {NK} {NK} 2>&1 | grep -E 'PROOF3|ERR|Segmentation'", 400,
            extra_env={"HIPBLASLT_TENSILE_LIBPATH": SIDE})
    print(f"SHAPE {M}_{NK}\n  STOCK {s.strip()}\n  OVER  {o.strip()}", flush=True)
print("DONE_WARM_PASS", flush=True)
