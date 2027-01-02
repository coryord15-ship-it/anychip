import os, subprocess, threading, time

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "c6_1795_build.log")

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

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
if not os.path.isdir(tree):
    beat(f"WALL: house tree {tree} absent — #1795 cannot run; result recorded")
    print("RESULT 1795 WALL tree-absent", flush=True)
    raise SystemExit(0)

beat("configuring static build")
with open(LOG, "w") as lf:
    r = subprocess.run("cmake -B build-static -DGGML_STATIC=ON -DCMAKE_BUILD_TYPE=Release",
                       shell=True, cwd=tree, stdout=lf, stderr=subprocess.STDOUT, timeout=600)
beat(f"configure rc={r.returncode}")
if r.returncode != 0:
    print(open(LOG).read()[-1500:], flush=True)
    print("RESULT 1795 FAIL configure", flush=True)
    raise SystemExit(0)

th = threading.Thread(target=heartbeat, daemon=True)
th.start()
t0 = time.time()
with open(LOG, "a") as lf:
    r = subprocess.run("cmake --build build-static -j8",
                       shell=True, cwd=tree, stdout=lf, stderr=subprocess.STDOUT, timeout=3000)
stop["stop"] = True
beat(f"build rc={r.returncode} in {time.time() - t0:.0f}s")
log_tail = open(LOG).read()[-1200:]
print(log_tail, flush=True)

binp = os.path.join(tree, "build-static", "bin", "llama-cli")
beat(f"build dir: {os.path.join(tree, 'build-static')}")
if os.path.exists(binp):
    chk = subprocess.run(f"file {binp}; ldd {binp} 2>&1 | head -3; ls -la {binp}",
                         shell=True, capture_output=True, text=True)
    print(chk.stdout, flush=True)
    print("RESULT 1795 BUILT", flush=True)
else:
    print("RESULT 1795 FAIL no-binary", flush=True)
beat("c6 1795 job complete")
