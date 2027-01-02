#!/usr/bin/env python3
import os, subprocess
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print(sh("ls -la /mnt/nvme-stage/auth-work/phase2/ | grep -E 'int8|DONE'; "
         "echo ---; ps -eo pid,stat,etime,comm | awk '$4 ~ /^python/ "
         "{print}' | head; echo ---; df -h /mnt/nvme-stage | tail -1"))
print("=== done ===")
