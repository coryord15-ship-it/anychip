#!/usr/bin/env python3
import subprocess, os
os.nice(10)
r = subprocess.run("grep -n 'BATTERY\|PROMPT' /mnt/nvme-stage/auth-work/runner.py | head; "
                   "sed -n '1,120p' /mnt/nvme-stage/auth-work/runner.py",
                   shell=True, capture_output=True, text=True)
print(r.stdout + r.stderr)
print("=== done ===")
