#!/usr/bin/env python3
"""Survey S0d: tab JS wiring, small chunks only. Read-only."""
import subprocess
def out(s=""): print(s, flush=True)
def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
F = "~/joe-link/joe-link-linux.py"
out("=== phases json ===")
out(run("cat ~/joe-link/hip-phases.json"))
out("=== linenos ===")
out(run(f"grep -n 'renderHip\\|let TAB\\|TAB=\\|id=\"tab\\|class=\"tab\\|pageHip\\|tickHip\\|setInterval' {F} | head -30"))
out("TABINSPECT2 DONE")
