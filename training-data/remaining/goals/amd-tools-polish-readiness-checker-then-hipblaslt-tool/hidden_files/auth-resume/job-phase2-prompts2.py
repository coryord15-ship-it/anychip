#!/usr/bin/env python3
import subprocess, os
os.nice(10)
r = subprocess.run("grep -n 'battery\\|Battery\\|BATTERY\\|prompt' "
                   "/mnt/nvme-stage/auth-work/runner.py | head -20; "
                   "awk '/battery|Battery|BATTERY/{found=NR} END{}' "
                   "/mnt/nvme-stage/auth-work/runner.py; "
                   "grep -n 'def \\|PROMPTS\\|prompts =' "
                   "/mnt/nvme-stage/auth-work/runner.py | head -20",
                   shell=True, capture_output=True, text=True)
print(r.stdout + r.stderr)
r2 = subprocess.run("sed -n '120,220p' /mnt/nvme-stage/auth-work/runner.py",
                    shell=True, capture_output=True, text=True)
print(r2.stdout + r2.stderr)
print("=== done ===")
