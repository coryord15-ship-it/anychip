SRC = "~/joe-link/joe-link-linux.py"
lines = open(SRC).read().splitlines()
for i,l in enumerate(lines):
    if "if key not in" in l: print(f"WL {i}: {l[:800]}")
    if "OPTKEYS" in l or "OPTLABELS" in l: print(f"OK {i}: {l[:800]}")
    if 'pageOptHipdnn' in l and 'div id' in l: print(f"DIV {i}: {l[:800]}")
    if 'pageOptRocjpeg' in l and 'div id' in l: print(f"DIV {i}: {l[:800]}")
    if 'tabOptHipdnn' in l and 'button' in l: print(f"BTNLINE {i}: {l[:2000]}")
print("[done] probe2")
import time; print("HOLD", flush=True); time.sleep(15)
