#!/usr/bin/env python3
import os
os.nice(10)
q = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-B8-X1.gguf"
if os.path.exists(q):
    os.remove(q)
    print("deleted B8-X1 Q8_0 (round complete)")
import subprocess
print(subprocess.run("df -h /mnt/nvme-stage | tail -1", shell=True,
                     capture_output=True, text=True).stdout)
print("=== done ===")
