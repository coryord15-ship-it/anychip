#!/usr/bin/env python3
"""Lane A: the engine's own full planned catalog, live on gpu0 (9070 XT).
Python version of the former lane-a-engine.sh (pr-guard bars executable
shell scripts in this repo). Same steps as the shell version, argv
lists, no shell. Uses the repo's own CLI + live_battery, same shape as
the firsttimer runbook but over the whole planned catalog.
"""
import glob, os, subprocess

HOME = os.path.expanduser("~")
ROOT = os.path.join(HOME, "anychip")
OUT = os.path.join(ROOT, "full_grid", "results", "lane-a")
os.makedirs(OUT, exist_ok=True)


def run(argv):
    print("+", " ".join(argv), flush=True)
    subprocess.run(argv, cwd=ROOT)


run([os.path.join(ROOT, ".venv", "bin", "anychip"), "plan", "--catalog",
     "planned", "--json", "--device", "gpu0", "--out", os.path.join(OUT, "plan")])
PY = os.path.join(HOME, "torch211-venv", "bin", "python")
run([PY, "-m", "live_battery", "--preflight"])
run([PY, "-m", "live_battery", "--live", "--catalog", "planned",
     "--device", "gpu0", "--out", os.path.join(OUT, "run")])
n = len(glob.glob(os.path.join(OUT, "run", "**", "*.json"), recursive=True))
print(f"result files: {n}")
print(f"CELLS {n}")
