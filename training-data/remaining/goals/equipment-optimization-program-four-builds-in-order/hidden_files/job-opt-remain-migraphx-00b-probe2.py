SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read(); lines=src.splitlines()
for i,l in enumerate(lines):
    if "shmemlat" in l or "Shmemlat" in l or "SHMEM" in l:
        print(f"L{i}: {l[:850]}")
print("[done] probe2")
import time; print("HOLD",flush=True); time.sleep(15)
