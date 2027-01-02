#!/usr/bin/env python3
"""Inspect what sweep-1024c actually produced: file list + CSV heads."""
import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""cd ~/joe-link/gap-probe/tune-smoke && echo ===FILES===; find sweep-out -type f | head -25; echo ===CSVHEADS===; for f in $(find sweep-out -name '*.csv' | head -4); do echo "--- $f"; head -3 "$f"; done; echo ===SWEEPLOGTAIL===; tail -5 sweep.log 2>/dev/null; echo ===SOLUTIONCOUNT===; grep -c 'solution-progress' sweep-out/2_BenchmarkData/*.csv 2>/dev/null | head -3""")
print(out, flush=True)
print("DONE_SWEEP_INSPECT", flush=True)
