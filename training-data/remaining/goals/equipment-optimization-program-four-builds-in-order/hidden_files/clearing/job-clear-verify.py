import os
print("=== restart-waiter.log (tail) ===")
p = "~/joe-link/restart-waiter.log"
print(open(p, errors="replace").read()[-2500:] if os.path.exists(p) else "MISSING")
print("=== record files ===")
for name in ["hip-phases.json", "survey-phases.json"]:
    fp = "~/joe-link/" + name
    print(name, os.path.exists(fp), os.path.getsize(fp) if os.path.exists(fp) else None)
print("=== backups ===")
import glob
for b in sorted(glob.glob("~/joe-link/joe-link-linux.py.bak-20261214-103*")):
    print(b, os.path.getsize(b))
src = open("~/joe-link/joe-link-linux.py").read()
print("SRC_LEN", len(src), "tabHip", src.count("tabHip"), "tabSurvey", src.count("tabSurvey"), "pageHip", src.count("pageHip"), "pageSurvey", src.count("pageSurvey"))
print("ROUTES_STILL", "/hip" in src, "/survey" in src)
print("[done] verify")
import time; print("HOLD", flush=True); time.sleep(30)
