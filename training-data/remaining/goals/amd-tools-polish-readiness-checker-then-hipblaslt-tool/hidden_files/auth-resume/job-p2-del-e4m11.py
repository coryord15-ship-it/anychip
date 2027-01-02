#!/usr/bin/env python3
import os
os.nice(10)
q = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-f16_e4m11.gguf"
if os.path.exists(q):
    os.remove(q)
    print("deleted f16_e4m11 Q8_0 (round complete, trimmed evals done)")
import subprocess
print(subprocess.run("df -h /mnt/nvme-stage | tail -1", shell=True,
                     capture_output=True, text=True).stdout)
print("=== done ===")
