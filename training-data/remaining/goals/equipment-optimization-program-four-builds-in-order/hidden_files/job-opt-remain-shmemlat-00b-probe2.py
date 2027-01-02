SRC="~/joe-link/joe-link-linux.py"
lines=open(SRC).read().splitlines()
for i,l in enumerate(lines):
    if "if key not in" in l: print(f"KEY {i}: {l.strip()[:1000]}")
    if "OPTKEYS" in l or "OPTLABELS" in l: print(f"OPT {i}: {l.strip()[:1000]}")
    if "tabOptSparselt" in l: print(f"TAB {i}: {l.strip()[:1200]}")
    if "pageOptSparselt" in l: print(f"PAGE {i}: {l.strip()[:1200]}")
    if "optsparselt" in l: print(f"SHOWK {i}: {l.strip()[:1200]}")
print("[done] probe2")
import time; print("HOLD",flush=True); time.sleep(20)
