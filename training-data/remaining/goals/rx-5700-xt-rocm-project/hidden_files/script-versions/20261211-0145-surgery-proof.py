#!/usr/bin/env python3
"""Surgery proof, re-run on a clean GPU. All screen runs are wrapped
in `timeout` and redirected to files (no pipes) so nothing can be
orphaned. The side .dat already carries the added entry
[1024, 2048, 1, 2048] -> 85920 from surgery1.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"

def run(cmd, timeout=700, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

def screen(tag, args, extra_env=None):
    out = run(f"timeout 400 ./screen1201 {args} > /tmp/scr_{tag}.txt 2>&1; grep -E 'SIZE|RESULT' /tmp/scr_{tag}.txt | head -2", 500, extra_env=extra_env)
    print(tag, out, flush=True)

screen("STOCK_1024", "1024 2048 2048")
screen("OVERRIDE_1024", "1024 2048 2048", {"HIPBLASLT_TENSILE_LIBPATH": SIDE})
screen("CTRL_STOCK", "2048 4096 4096")
screen("CTRL_OVERRIDE", "2048 4096 4096", {"HIPBLASLT_TENSILE_LIBPATH": SIDE})
print("DONE_SURGERY_PROOF", flush=True)
