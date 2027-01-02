import os, glob
for f in sorted(glob.glob("/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-B8-X1*")):
    print(f, os.path.getsize(f))
import subprocess; print(subprocess.run("df -h /mnt/nvme-stage | tail -1", shell=True, capture_output=True, text=True).stdout)
print("=== done ===")
