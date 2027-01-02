import subprocess, os, threading, time
os.nice(10)
stop = False
def hb():
    n = 0
    while not stop:
        time.sleep(60); n += 1
        print(f"[hb] build slice alive {n} min", flush=True)
t = threading.Thread(target=hb, daemon=True); t.start()
r = subprocess.run("cmake --build ~/hipdnn-build -j8 > ~/hipdnn-build.log 2>&1; echo BUILD_RC=$?",
                   shell=True, capture_output=True, text=True, timeout=6600)
stop = True
print(r.stdout.strip()[-300:], r.stderr[-300:])
out = subprocess.run("tail -25 ~/hipdnn-build.log; echo ---; grep -c 'Building CXX' ~/hipdnn-build.log; grep -m 5 -i 'error:' ~/hipdnn-build.log",
                     shell=True, capture_output=True, text=True)
print(out.stdout, out.stderr)
print("[done] hipdnn-buildslice")
print("HOLD", flush=True); time.sleep(20)
