#!/usr/bin/env python3
"""gfx1201 widened sweep (Cory's call: ~200 candidates), M=1024, N=K=2048, FP16.
Fork: ThreadTile 8 x WorkGroup 6 x DepthU 3 x PrefetchGlobalRead 2 = 288
combos (Tensile prunes invalid ones; first sweep kept 43 of 72).
Collector reads the wide 00_Final.csv format (solution names in header,
GFLOPS in the data row). Stock pick at this size: 35.07 TF.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
PYLIBS = "~/joe-link/gap-probe/pylibs"
SMOKE = "~/joe-link/gap-probe/tune-smoke"
CLIENT = "~/joe-link/gap-probe/tune-smoke/build/client/tensile-client"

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

print("=== build wide sweep yaml ===", flush=True)
rc, out = run(f"""python3 - <<'EOF'
import yaml
d = yaml.safe_load(open('{SMOKE}/smoke.yaml'))
grp = d['BenchmarkProblems'][0]
bp = next((x for x in grp if isinstance(x, dict) and ('ForkParameters' in x or 'ProblemSizes' in x)), None)
assert bp is not None, 'no run-params dict found'
bp['ForkParameters'] = [
    {{'ThreadTile': [[8,8],[16,8],[8,16],[16,16],[32,8],[8,32],[32,16],[16,32]]}},
    {{'WorkGroup': [[16,8,1],[8,16,1],[16,16,1],[32,8,1],[8,32,1],[32,16,1]]}},
    {{'DepthU': [8,16,32]}},
    {{'PrefetchGlobalRead': [True, False]}},
    {{'KernelLanguage': ['Assembly']}},
    {{'EdgeType': ['ShiftPtr']}},
]
yaml.safe_dump(d, open('{SMOKE}/sweepwide.yaml','w'), default_flow_style=False)
print('WROTE sweepwide.yaml')
EOF""", 120)
print(out, flush=True)
if "WROTE" not in out:
    print("SWEEP_FAILED yaml-build", flush=True)
    raise SystemExit(20)

print("PROGRESS label=sweep-wide done=0 total=2 value=benchmarking", flush=True)
run("rm -rf sweep-wide-out", 60, cwd=SMOKE)
T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"
rc, out = run_watched(f"python3 {T} sweepwide.yaml sweep-wide-out --arch gfx1201 --prebuilt-client {CLIENT}", "sweep-wide.log", 5400, cwd=SMOKE, env_extra={"PYTHONPATH": PYLIBS})
print(out[-2000:], flush=True)
print("sweep rc:", rc, flush=True)

print("PROGRESS label=sweep-wide done=1 total=2 value=collect-best", flush=True)
rc, out = run("""python3 - <<'EOF'
import csv, glob
rows = []
for f in glob.glob('sweep-wide-out/1_BenchmarkProblems/*/Data/00_Final.csv'):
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
for g, n in rows[:5]:
    print(f"BEST {g:.1f} GFLOPS sol={n}")
print(f"CANDIDATES {len(rows)}")
EOF""", 120, cwd=SMOKE)
print(out, flush=True)
if "CANDIDATES" not in out:
    print("SWEEP_FAILED no-results", flush=True)
    raise SystemExit(21)
print("DONE_SWEEP_WIDE", flush=True)
