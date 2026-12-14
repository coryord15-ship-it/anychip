import os, subprocess
for p in ("/tmp/smoke_dbg", "/tmp/smoke2_dbg"):
    if os.path.isfile(p):
        r = subprocess.run(["file", p], capture_output=True, text=True)
        print(p, os.path.getsize(p), r.stdout.strip()[:80], flush=True)
    else:
        print(p, "MISSING", flush=True)
print("DONE_CHK", flush=True)
