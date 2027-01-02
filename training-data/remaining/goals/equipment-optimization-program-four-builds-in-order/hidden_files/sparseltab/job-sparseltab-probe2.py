src=open("~/joe-link/joe-link-linux.py").read(); lines=src.splitlines()
for i,l in enumerate(lines):
    if "if key not in" in l: print(f"WL {i}: {l[:900]}")
    if 'tabOptRocshmem' in l and 'className' not in l and 'onclick' not in l: print(f"BTN {i}: {l[:2500]}")
    if 'pageOptRocshmem' in l and 'style.display' not in l: print(f"DIV {i}: {l[:900]}")
    if 'OPTKEYS' in l: print(f"KEYS {i}: {l[:900]}")
    if 'OPTLABELS' in l: print(f"LAB {i}: {l[:900]}")
print("[done] probe2")
import time; time.sleep(15)
