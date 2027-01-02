import subprocess, os, sys, threading, time

d = os.path.expanduser("~/anychip-live")
ac = os.path.join(d, ".venv", "bin", "anychip")
logpath = os.path.join(d, "live-run-output.txt")

print("live run starting ->", logpath, flush=True)
t0 = time.time()
with open(logpath, "w") as lf:
    p = subprocess.Popen([ac, "run", "--live", "--catalog", "planned"],
                         cwd=d, stdout=lf, stderr=subprocess.STDOUT)
    while p.poll() is None:
        time.sleep(60)
        sz = os.path.getsize(logpath) if os.path.exists(logpath) else 0
        print(f"heartbeat elapsed={int(time.time()-t0)}s log_bytes={sz}", flush=True)
        if time.time() - t0 > 6600:
            p.kill()
            print("KILLED at 6600s cap", flush=True)
            break
    rc = p.returncode
print("live run exit", rc, "elapsed", int(time.time() - t0), "s", flush=True)

with open(logpath) as lf:
    lines = lf.read().splitlines()
print("output lines:", len(lines), flush=True)
for line in lines[:20]:
    print("  head:", line, flush=True)
for line in lines[-25:]:
    print("  tail:", line, flush=True)

rd = os.path.join(d, "results")
for root, dirs, files in os.walk(rd):
    for f in files:
        fp = os.path.join(root, f)
        print("  result file:", os.path.relpath(fp, d), os.path.getsize(fp), flush=True)
print("done", flush=True)
