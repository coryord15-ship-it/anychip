#!/usr/bin/env python3
"""Repeat the full sweep under the override to settle whether the
shape-117 death in take 2 was flaky or systematic. Heartbeat prints
every ~45 s. Digest at the end compares defaults stock vs override
using warm-artifact-aware eyes: it only lists shapes.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"

def run(cmd, timeout=300, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

run("pkill -9 -f 'screen1201$'; sleep 1; rm -f screen-override3-results.txt; "
    "HIPBLASLT_TENSILE_LIBPATH=" + SIDE + " nohup ./screen1201 > screen-override3-results.txt 2>&1 & echo started", 60)
deadline = time.time() + 3900
last = ""
while time.time() < deadline:
    time.sleep(45)
    tail = run("grep -E 'PROGRESS|SCREEN_ALL_DONE' screen-override3-results.txt | tail -1", 60).strip()
    if tail != last:
        print("HEARTBEAT", tail, flush=True)
        last = tail
    if "SCREEN_ALL_DONE" in tail:
        break
    if not run("pgrep -f 'screen1201$' | head -1", 60).strip():
        print("screen process exited", flush=True)
        break
print("RESULT lines:", run("grep -c 'RESULT' screen-override3-results.txt", 60).strip(), flush=True)
print(run("tail -2 screen-override3-results.txt", 60), flush=True)
print("DONE_SWEEP_OVERRIDE3", flush=True)
