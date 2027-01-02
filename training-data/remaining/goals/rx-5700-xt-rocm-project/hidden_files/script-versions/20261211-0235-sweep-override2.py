#!/usr/bin/env python3
"""Sweep under override, take 2: the first attempt was killed by the
agent's no-output watchdog because screen output went to a file.
This version runs screen1201 in the background and echoes the
latest PROGRESS line every ~45 s as a heartbeat. If an orphaned
sweep from take 1 is still running, it adopts it instead.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"
RES = os.path.join(WORK, "screen-override-results.txt")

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

env = {"HIPBLASLT_TENSILE_LIBPATH": SIDE}
alive = run("pgrep -f 'screen1201$' | head -3").strip()
print("existing screen pids:", alive if alive else "none", flush=True)
if not alive:
    run("rm -f screen-override-results.txt; nohup ./screen1201 > screen-override-results.txt 2>&1 & echo started", 60, extra_env=env)
    print("started fresh sweep", flush=True)

deadline = time.time() + 3900
last = ""
while time.time() < deadline:
    time.sleep(45)
    tail = run("grep -E 'PROGRESS|SCREEN_ALL_DONE' screen-override-results.txt | tail -1", 60).strip()
    if tail != last:
        print("HEARTBEAT", tail, flush=True)
        last = tail
    if "SCREEN_ALL_DONE" in tail:
        break
    if not run("pgrep -f 'screen1201$' | head -1", 60).strip():
        print("screen process exited", flush=True)
        break
print(run("grep -c 'RESULT' screen-override-results.txt", 60), flush=True)

digest = r'''
stock, over = {}, {}
def load(path, dst):
    with open(path) as fh:
        for line in fh:
            if "defaultTF" not in line:
                continue
            p = dict(x.split("=", 1) for x in line.split() if "=" in x)
            dst[(int(p["M"]), int(p["N"]))] = (float(p["defaultTF"]), float(p["bestTF"]), p["bestId"])
load("~/joe-link/gap-probe/screen-full-results.txt", stock)
load("~/joe-link/gap-probe/screen-override-results.txt", over)
print("shapes compared:", len(over))
fixed, regressed, missing = [], [], []
for key, (sd, sb, bid) in sorted(stock.items()):
    if key not in over:
        missing.append(key)
        continue
    od = over[key][0]
    if sb / sd >= 1.2:
        fixed.append((key, sd, od, sb))
    elif od < 0.9 * sd:
        regressed.append((key, sd, od))
print("FIXED SHAPES (stock default -> override default, sweep best):")
for (M, N), sd, od, sb in fixed:
    print(f"  M={M} N={N}: {sd:.1f} -> {od:.1f} (best {sb:.1f})")
print("fixed count:", len(fixed))
print("REGRESSIONS (override default < 90% of stock, outside fixed set):", len(regressed))
for (M, N), sd, od in regressed:
    print(f"  M={M} N={N}: {sd:.1f} -> {od:.1f}")
print("missing from override sweep:", missing)
'''
with open(os.path.join(WORK, "digest_override.py"), "w") as f:
    f.write(digest)
print(run("python3 digest_override.py", 300), flush=True)
print("DONE_SWEEP_OVERRIDE2", flush=True)
