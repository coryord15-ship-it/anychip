import os, glob, subprocess
print(subprocess.run(["ls", "-la", "~/joe-link/"], capture_output=True, text=True).stdout)
for pat in ["~/joe-link/jobs/20261214-101949*", "~/joe-link/*20261214-101949*", "~/joe-link/logs/*", "~/joe-link/jobs/*"]:
    print("GLOB", pat, glob.glob(pat)[:20])
hits = subprocess.run(["find", "~/joe-link", "-maxdepth", "3", "-name", "*101949*"], capture_output=True, text=True).stdout
print("FIND", hits)
for h in hits.split():
    if os.path.isdir(h):
        print("DIR", h, os.listdir(h))
        for f in os.listdir(h):
            p = os.path.join(h, f)
            if os.path.isfile(p):
                print("=== FILE", p)
                print(open(p, errors="replace").read()[-4000:])
    elif os.path.isfile(h):
        print("=== FILE", h)
        print(open(h, errors="replace").read()[-4000:])
print("SRC backups:", sorted(glob.glob("~/joe-link/joe-link-linux.py.bak-*"))[-5:])
print("[done] opt-watchfix-read1")
import time
print("READ1_CAPTURE_HOLD", flush=True)
time.sleep(25)
