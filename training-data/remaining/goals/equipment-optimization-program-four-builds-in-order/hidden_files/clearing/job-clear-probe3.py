import os, glob
SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read()
print("SRC_LEN", len(src))
for needle in ["tabHip","tabSurvey","pageHip","pageSurvey"]:
    print(needle, src.count(needle))
for i,l in enumerate(src.splitlines(),1):
    if any(n in l for n in ["tabHip","tabSurvey","pageHip","pageSurvey","let TAB="]):
        print(f"L{i}: {l[:600]}")
print("--- hip/survey files ---")
for p in sorted(glob.glob("~/joe-link/*hip*")+glob.glob("~/joe-link/*survey*")+glob.glob("~/joe-link/*Hip*")+glob.glob("~/joe-link/*Survey*")):
    print(p, os.path.getsize(p) if os.path.isfile(p) else "DIR")
print("[done] probe3")
import time; print("HOLD", flush=True); time.sleep(30)
