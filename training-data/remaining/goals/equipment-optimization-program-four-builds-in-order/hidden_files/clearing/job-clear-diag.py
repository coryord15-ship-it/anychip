import os
jp = "~/joe-link/jobs/20261214-103710-opt-clear-patch3/job.py"
jl = open(jp).read().splitlines()
for i, l in enumerate(jl, 1):
    if "chr(92)" in l or "TABBAR" in l:
        print("JOBPY", i, repr(l)[:400])
src = open("~/joe-link/joe-link-linux.py").read().splitlines()
for i, l in enumerate(src, 1):
    if "tabOptPlan" in l and "<button" in l:
        print("SRC_TABBAR", i, repr(l)[:400])
    if "pageOptPlan" in l and "<div" in l:
        print("SRC_DIV", i, repr(l)[:300])
    if l.strip().startswith("let TAB"):
        print("SRC_TAB", i, repr(l)[:200])
print("[done] diag")
import time; print("HOLD", flush=True); time.sleep(30)
