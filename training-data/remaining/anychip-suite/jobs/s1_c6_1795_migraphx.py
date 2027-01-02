import os, subprocess, threading, time

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "c6_1795_build2.log")

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def sh(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()

# ---- MIGraphX presence (Cory lifted the testing exception, Jan 1 12:41) ----
beat("migx presence check")
print(sh("ls /opt/rocm/lib/ 2>/dev/null | grep -i migraphx | head; "
         "ls /opt/rocm/bin/ 2>/dev/null | grep -i migraphx | head; "
         "which migraphx-driver 2>/dev/null; "
         "ls /opt/rocm/include/migraphx 2>/dev/null | head -5; "
         "python3 -c 'import migraphx; print(\"py migraphx\", migraphx.__version__)' 2>&1 | head -2; "
         "~/torch211-venv/bin/python -c 'import migraphx; print(\"venv migraphx ok\")' 2>&1 | head -2"), flush=True)
beat("migx check done")

# ---- 1795 retry: add BUILD_SHARED_LIBS=OFF --------------------------------
stop = {"stop": False}
def heartbeat():
    n = 0
    while not stop["stop"]:
        time.sleep(55)
        n += 1
        tail = ""
        try:
            with open(LOG) as f:
                lines = f.readlines()
            tail = lines[-1].strip()[:100] if lines else ""
        except Exception:
            pass
        beat(f"build running {n * 55}s — last: {tail}")

tree = os.path.expanduser("~/wave4-llama/src")
beat("configuring static build (retry, BUILD_SHARED_LIBS=OFF)")
with open(LOG, "w") as lf:
    r = subprocess.run("cmake -B build-static -DGGML_STATIC=ON -DBUILD_SHARED_LIBS=OFF "
                       "-DCMAKE_BUILD_TYPE=Release",
                       shell=True, cwd=tree, stdout=lf, stderr=subprocess.STDOUT, timeout=600)
beat(f"configure rc={r.returncode}")
if r.returncode != 0:
    print(open(LOG).read()[-1200:], flush=True)
    print("RESULT 1795 FAIL configure2", flush=True)
    raise SystemExit(0)

th = threading.Thread(target=heartbeat, daemon=True)
th.start()
t0 = time.time()
with open(LOG, "a") as lf:
    r = subprocess.run("cmake --build build-static -j8",
                       shell=True, cwd=tree, stdout=lf, stderr=subprocess.STDOUT, timeout=3000)
stop["stop"] = True
beat(f"build rc={r.returncode} in {time.time() - t0:.0f}s")
print(open(LOG).read()[-1000:], flush=True)
binp = os.path.join(tree, "build-static", "bin", "llama-cli")
if os.path.exists(binp):
    print(sh(f"file {binp}; ldd {binp} 2>&1 | head -3; ls -la {binp}"), flush=True)
    print("RESULT 1795 BUILT", flush=True)
else:
    print("RESULT 1795 FAIL no-binary2", flush=True)
beat("job complete")
