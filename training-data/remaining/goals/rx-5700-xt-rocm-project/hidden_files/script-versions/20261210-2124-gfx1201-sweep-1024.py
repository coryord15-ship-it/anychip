#!/usr/bin/env python3
"""gfx1201 tuning sweep, worst size first: M=1024, N=K=2048, FP16.
Loads the proven smoke.yaml as the template, widens ForkParameters to a
72-candidate grid (ThreadTile 6 x WorkGroup 4 x DepthU 3, Assembly,
ShiftPtr), runs Tensile with the prebuilt client, and reports the best
candidate's GFLOPS + solution name from the benchmark CSV.
Stock default pick at this size measured 35.07 TF (stage-1 probe).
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

print("=== build sweep yaml from smoke template ===", flush=True)
rc, out = run(f"""python3 - <<'EOF'
import yaml
d = yaml.safe_load(open('{SMOKE}/smoke.yaml'))
print('TOP TYPE:', type(d).__name__)
grp = d['BenchmarkProblems'][0]
bp = next((x for x in grp if isinstance(x, dict) and ('ForkParameters' in x or 'ProblemSizes' in x)), None)
assert bp is not None, 'no run-params dict found in problem group'
print('BP KEYS:', list(bp.keys()))
print('OLD FORK:', bp.get('ForkParameters'))
bp['ForkParameters'] = [
    {{'ThreadTile': [[8,8],[16,8],[8,16],[16,16],[32,8],[8,32]]}},
    {{'WorkGroup': [[16,8,1],[8,16,1],[16,16,1],[32,8,1]]}},
    {{'DepthU': [8,16,32]}},
    {{'KernelLanguage': ['Assembly']}},
    {{'EdgeType': ['ShiftPtr']}},
]
yaml.safe_dump(d, open('{SMOKE}/sweep1024.yaml','w'), default_flow_style=False)
print('WROTE sweep1024.yaml')
EOF""", 120)
print(out, flush=True)
if "WROTE" not in out:
    print("SWEEP_FAILED yaml-build", flush=True)
    raise SystemExit(20)

print("PROGRESS label=sweep-1024 done=0 total=2 value=benchmarking-72-candidates", flush=True)
run("rm -rf sweep-out", 60, cwd=SMOKE)
T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"
rc, out = run_watched(f"python3 {T} sweep1024.yaml sweep-out --arch gfx1201 --prebuilt-client {CLIENT}", "sweep.log", 5400, cwd=SMOKE, env_extra={"PYTHONPATH": PYLIBS})
print(out[-2000:], flush=True)
print("sweep rc:", rc, flush=True)

print("PROGRESS label=sweep-1024 done=1 total=2 value=collect-best", flush=True)
rc, out = run("""python3 - <<'EOF'
import csv, glob
best = []
for f in glob.glob('sweep-out/2_BenchmarkData/*.csv'):
    for row in csv.DictReader(open(f)):
        try:
            g = float(row['gflops'])
        except Exception:
            continue
        best.append((g, row['solution'], row['validation'], row['time-us']))
best.sort(reverse=True)
for g, s, v, t in best[:5]:
    print(f"BEST {g:.1f} GFLOPS sol={s} valid={v} time-us={t}")
print(f"CANDIDATES {len(best)}")
EOF""", 120, cwd=SMOKE)
print(out, flush=True)
if "CANDIDATES" not in out:
    print("SWEEP_FAILED no-results", flush=True)
    raise SystemExit(21)
print("DONE_SWEEP1024", flush=True)
