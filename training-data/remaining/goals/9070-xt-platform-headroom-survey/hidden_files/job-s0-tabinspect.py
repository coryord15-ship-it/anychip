#!/usr/bin/env python3
"""Survey S0c: fetch watch-page tab implementation details. Read-only."""
import os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
F = "~/joe-link/joe-link-linux.py"
out("=== hip-phases.json ===")
out(run("cat ~/joe-link/hip-phases.json"))
out("=== sysinfo bits ===")
out(run("free -g | head -2; lscpu | grep -i numa; cat /opt/rocm/.info/version"))
out("=== tab buttons / TAB wiring ===")
out(run(f"grep -n 'TAB\\|tabbtn\\|data-tab\\|pageHip\\|pageJobs\\|pageMon' {F} | head -40"))
out("=== lines 1040-1200 ===")
out(run(f"sed -n '1040,1200p' {F}"))
out("TABINSPECT DONE")
