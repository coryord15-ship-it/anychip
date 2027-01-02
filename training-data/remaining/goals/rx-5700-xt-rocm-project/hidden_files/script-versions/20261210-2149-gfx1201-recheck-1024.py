#!/usr/bin/env python3
"""Recheck M=1024 with the exact round-2 config (best 29.2 TF at 21:28)
while sampling rocm-smi clocks/power/temp every 5s. The band2c run at
21:45 scored the same grid at 16.4 TF — find out if clocks explain it.
"""
import subprocess, os, time, threading

PYLIBS = "~/joe-link/gap-probe/pylibs"
SMOKE = "~/joe-link/gap-probe/tune-smoke"
CLIENT = "~/joe-link/gap-probe/tune-smoke/build/client/tensile-client"
WORK = SMOKE

def run(cmd, timeout=300, cwd=WORK, env_extra=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

samples = []
stop = threading.Event()
def sampler():
    while not stop.is_set():
        rc, out = run("rocm-smi --showclocks --showpower --showtemp 2>/dev/null | grep -iE 'sclk|power|temp' | head -6", 20)
        samples.append(out.replace("\n", " | ")[:220])
        time.sleep(5)

t = threading.Thread(target=sampler, daemon=True)
t.start()

run("rm -rf recheck-out", 60, cwd=SMOKE)
T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"
env = dict(os.environ); env["PYTHONPATH"] = PYLIBS; env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
t0 = time.time()
p = subprocess.Popen(f"python3 {T} sweepwide.yaml recheck-out --arch gfx1201 --prebuilt-client {CLIENT}",
                     shell=True, cwd=SMOKE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
while p.poll() is None:
    if time.time() - t0 > 1200:
        p.kill(); break
    print(f"HEARTBEAT recheck elapsed={int(time.time()-t0)}s", flush=True)
    time.sleep(45)
stop.set()
print("tensile rc:", p.returncode, flush=True)

rc, out = run("""python3 - <<'EOF'
import csv, glob
rows = []
for f in glob.glob('recheck-out/1_BenchmarkProblems/*/Data/00_Final.csv'):
    rdr = csv.reader(open(f))
    hdr = next(rdr)
    for row in rdr:
        if not row or len(row) < 13:
            continue
        for name, val in zip(hdr[12:], row[12:]):
            try:
                rows.append((float(val), name))
            except Exception:
                pass
rows.sort(reverse=True)
for g, n in rows[:3]:
    print(f"BEST {g:.1f} GFLOPS sol={n}")
print(f"CANDIDATES {len(rows)}")
EOF""", 120, cwd=SMOKE)
print(out, flush=True)
print("=== CLOCK SAMPLES (first/mid/last) ===", flush=True)
if samples:
    print("FIRST:", samples[0], flush=True)
    print("MID:", samples[len(samples)//2], flush=True)
    print("LAST:", samples[-1], flush=True)
print("DONE_RECHECK_1024", flush=True)
