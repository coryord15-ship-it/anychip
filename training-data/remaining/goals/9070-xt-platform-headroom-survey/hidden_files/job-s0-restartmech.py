#!/usr/bin/env python3
"""Survey S0f: how does the agent service restart when idle? Read-only."""
import subprocess
def out(s=""): print(s, flush=True)
def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
out("=== units ===")
out(run("systemctl --user list-units --type=service --no-legend 2>/dev/null | grep -i -E 'joe|link'; systemctl --user status joe-link --no-pager 2>/dev/null | head -6"))
out("=== restart_when_idle.py ===")
out(run("cat ~/joe-link/restart_when_idle.py"))
out("=== a waiter ===")
out(run("cat ~/joe-link/gridswitch_restart_waiter.py"))
out("RESTARTMECH DONE")
