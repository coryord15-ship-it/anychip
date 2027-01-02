#!/usr/bin/env python3
"""Final validation: run the FULL 128-shape sweep under the
override and compare each shape's default pick speed against the
stock sweep. Fixed shapes should jump to ~their best; every other
shape should stay at its stock default (no regressions).
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"

def run(cmd, timeout=4000, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print(run("timeout 3900 ./screen1201 > screen-override-results.txt 2>&1; tail -1 screen-override-results.txt", 3950,
          extra_env={"HIPBLASLT_TENSILE_LIBPATH": SIDE}), flush=True)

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
print(run("python3 digest_override.py"), flush=True)
print("DONE_SWEEP_OVERRIDE", flush=True)
