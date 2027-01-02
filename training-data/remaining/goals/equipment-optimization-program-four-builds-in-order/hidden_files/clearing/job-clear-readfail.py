import os, glob, subprocess
jid="20261214-103514-opt-clear-patch"
hits=subprocess.run(["find","~/joe-link","-maxdepth","3","-name","*103514*"],capture_output=True,text=True).stdout
print("FIND", hits)
for h in hits.split():
    if os.path.isdir(h):
        print("DIR", h, os.listdir(h))
        for f in sorted(os.listdir(h)):
            p=os.path.join(h,f)
            if os.path.isfile(p):
                print("=== FILE", p, os.path.getsize(p))
                print(open(p, errors="replace").read()[-5000:])
    elif os.path.isfile(h):
        print("=== FILE", h); print(open(h, errors="replace").read()[-5000:])
# also check if source was partially patched / backup created
import glob as g
print("BACKUPS_TODAY", [x for x in sorted(g.glob("~/joe-link/joe-link-linux.py.bak-20261214-1035*"))])
src=open("~/joe-link/joe-link-linux.py").read()
print("SRC_LEN_NOW", len(src), "tabHip", src.count("tabHip"))
print("[done] readfail")
import time; print("HOLD", flush=True); time.sleep(30)
