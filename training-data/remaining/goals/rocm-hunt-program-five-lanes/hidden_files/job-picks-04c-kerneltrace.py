#!/usr/bin/env python3
import glob, os, subprocess
os.nice(10)
WORK = "~/hunt-picks"
def run(cmd, timeout=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=WORK)
    return ((p.stdout or "") + (p.stderr or "")).strip()
run("rm -rf profcsv")
o = run("TENSILE_AUTO_GSU_ALGO=1 rocprofv3 --kernel-trace --output-format csv --output-directory profcsv --output-file kt -- ./roc_gemm 2048 2048 2048 N N 3 1 0 2>&1 | tail -2")
print(o[-500:])
for f in glob.glob(f"{WORK}/profcsv/*.csv"):
    txt = open(f, errors="replace").read()
    print(f"== {os.path.basename(f)} {len(txt)} chars ==")
    for line in txt.splitlines()[:15]:
        print(line[:400])
print("DONE")
