import subprocess, os, threading, time
os.nice(10)
stop = False
def hb():
    n = 0
    while not stop:
        time.sleep(60); n += 1; print(f"[hb] plugin build {n} min", flush=True)
threading.Thread(target=hb, daemon=True).start()
r = subprocess.run("cmake --build ~/hipdnn-plugin-build -j8 > ~/hipdnn-plugin-build.log 2>&1; echo PBUILD_RC=$?",
                   shell=True, capture_output=True, text=True, timeout=6600)
stop = True
print(r.stdout.strip()[-300:])
out = subprocess.run("tail -15 ~/hipdnn-plugin-build.log; echo ===ARTIFACTS===; find ~/hipdnn-plugin-build -name '*.so' -o -name 'ExampleProviderSample' -o -name '*Test*' -type f | grep -v CMakeFiles | head -30",
                     shell=True, capture_output=True, text=True)
print(out.stdout, out.stderr)
print("[done] plugin-compile")
print("HOLD", flush=True); time.sleep(20)
