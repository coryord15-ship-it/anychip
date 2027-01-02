import os, glob, re, json, hashlib
SRC="~/joe-link/joe-link-linux.py"
print("SRC exists", os.path.exists(SRC), os.path.getsize(SRC) if os.path.exists(SRC) else None)
src=open(SRC).read()
for needle in ["tabHip","tabSurvey","pageHip","pageSurvey","tabOptPlan","pageOptPlan","let TAB=","TAB='hip'","tickHip","tickSurvey","renderHip","renderSurvey"]:
    print(needle, src.count(needle))
# print lines containing those needles, truncated
for i,l in enumerate(src.splitlines(),1):
    if any(n in l for n in ["tabHip","tabSurvey","pageHip","pageSurvey","let TAB","tickHip();","tickSurvey();"]):
        print(f"L{i}: {l[:500]}")
print("--- record files in ~/joe-link ---")
for p in sorted(glob.glob("~/joe-link/*")):
    try:
        print(p, os.path.getsize(p))
    except Exception as e:
        print(p, "ERR", e)
print("[done] clear-probe")
import time
print("PROBE_CAPTURE_HOLD", flush=True)
time.sleep(40)
