#!/usr/bin/env python3
import subprocess, os
os.nice(10)
r = subprocess.run("sed -n '24,35p' /mnt/nvme-stage/auth-work/runner.py",
                   shell=True, capture_output=True, text=True)
print(repr(r.stdout))
print(r.stdout + r.stderr)
print("=== done ===")
