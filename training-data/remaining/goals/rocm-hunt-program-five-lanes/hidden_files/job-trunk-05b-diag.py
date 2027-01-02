#!/usr/bin/env python3
"""Lane 4 job05b: diagnose job05's termination right after the damage pass.
Lists phase2 artifacts with sizes, checks the DONE marker, and pulls the
joe-link journal tail for an oomd/kill signature."""
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"ERR {e}"
out(run("ls -la /mnt/nvme-stage/auth-work/phase2/ | grep -E 'gguf|DONE|trunkmix'; df -h /mnt/nvme-stage | tail -1"))
out("JOURNAL:\n" + run("journalctl --user -u joe-link.service --since '2026-12-14 04:40' --no-pager 2>/dev/null | tail -n 25")[-2500:])
out("JOB05B DONE")
