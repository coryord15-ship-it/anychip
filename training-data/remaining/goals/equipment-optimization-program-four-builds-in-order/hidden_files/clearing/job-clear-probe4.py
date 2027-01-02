SRC="~/joe-link/joe-link-linux.py"
lines=open(SRC).read().splitlines()
for idx in [891,892,893,901,902,903,904,913,914,917,918,919,920,929,930,931,939,940,941,942,943,944]:
    if 0 <= idx < len(lines):
        print(idx+1, repr(lines[idx])[:700])
print("[done] probe4")
import time; print("HOLD", flush=True); time.sleep(30)
