# cleanup-2-recyclebin.py -- Cory's cleanup, action 2.
# Empty the C: Recycle Bin and verify. ASCII only.
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def free_gb(letter):
    total, used, free = shutil.disk_usage(letter + ":\\")
    return free / 1e9


def bin_size():
    base = r"C:\$Recycle.Bin"
    total = 0
    if os.path.isdir(base):
        for root, dirs, files in os.walk(base):
            for f in files:
                try:
                    total += os.path.getsize(
                        os.path.join(root, f))
                except OSError:
                    pass
    return total


print(f"before: C: free {free_gb('C'):.2f} GB; "
      f"bin size {bin_size()/1e9:.2f} GB", flush=True)

r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Clear-RecycleBin -DriveLetter C -Force "
     "-ErrorAction SilentlyContinue; 'clear rc ok'"],
    capture_output=True, text=True, timeout=3000)
print("powershell out:", (r.stdout or "").strip(), flush=True)
print("powershell err:", (r.stderr or "")[:500], flush=True)
print("powershell rc:", r.returncode, flush=True)

print(f"after: C: free {free_gb('C'):.2f} GB; "
      f"bin size {bin_size()/1e9:.3f} GB", flush=True)
print("RECYCLEBIN DONE", flush=True)
