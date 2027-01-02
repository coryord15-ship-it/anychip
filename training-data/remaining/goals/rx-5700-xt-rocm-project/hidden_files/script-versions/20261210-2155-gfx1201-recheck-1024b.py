#!/usr/bin/env python3
"""Recheck M=1024, FIX B: the first recheck deadlocked — Tensile's output
went to a pipe nobody drained, the pipe filled, Tensile blocked forever.
This version uses the proven file-redirect watched runner. Clock/power/
temp sampler every 5s throughout.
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

def run_watched(cmd, logname, timeout_s, cwd=WORK, env_extra=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if env_extra:
        env.update(env_extra)
    logpath = os.path.join(cwd, logname)
    rcpath = logpath + ".rc"
    if os.path.exists(rcpath):
        os.remove(rcpath)
    full = f"({cmd}) > {logpath} 2>&1; echo $? > {rcpath}"
    p = subprocess.Popen(full, shell=True, cwd=cwd, env=env)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if os.path.exists(rcpath):
            break
        time.sleep(45)
        tail = ""
        try:
            with open(logpath) as f:
                lines = f.read().splitlines()
            tail = lines[-1][:110] if lines else ""
        except Exception:
            pass
        print(f"HEARTBEAT {logname} elapsed={int(time.time()-t0)}s last: {tail}", flush=True)
    if not os.path.exists(rcpath):
        p.kill()
        return -99, "WATCHED TIMEOUT"
    with open(rcpath) as f:
        rc = int(f.read().strip())
    with open(logpath) as f:
        content = f.read()
    return rc, content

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
rc, out = run_watched(f"python3 {T} sweepwide.yaml recheck-out --arch gfx1201 --prebuilt-client {CLIENT}", "recheck.log", 2400, cwd=SMOKE, env_extra={"PYTHONPATH": PYLIBS})
stop.set()
print(out[-1200:], flush=True)
print("tensile rc:", rc, flush=True)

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
print("DONE_RECHECK_1024B", flush=True)
