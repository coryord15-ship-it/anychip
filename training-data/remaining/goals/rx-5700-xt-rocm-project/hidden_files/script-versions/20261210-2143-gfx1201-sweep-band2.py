#!/usr/bin/env python3
"""Band sweep, corrected: the first band run set ProblemSizes on the wrong
dict (the fork dict has no ProblemSizes key) and silently re-ran M=1024.
This version prints both dicts' keys, sets ProblemSizes on the dict that
actually holds it, and runs M in {512, 640, 768, 896, 1024} (1024 included
as a same-conditions recheck). Round-2 fork grid.
"""
import subprocess, os, time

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

print("=== build band2 yaml ===", flush=True)
rc, out = run("""python3 - <<'EOF'
import yaml
d = yaml.safe_load(open('~/joe-link/gap-probe/tune-smoke/smoke.yaml'))
grp = d['BenchmarkProblems'][0]
for i, x in enumerate(grp):
    if isinstance(x, dict):
        print(f'GRP[{i}] keys:', sorted(x.keys()))
fork_d = next((x for x in grp if isinstance(x, dict) and 'ForkParameters' in x), None)
assert fork_d is not None
bfp = fork_d.get('BenchmarkFinalParameters') or []
size_d = next((x for x in bfp if isinstance(x, dict) and 'ProblemSizes' in x), None)
print('OLD ProblemSizes:', size_d.get('ProblemSizes') if size_d else 'NOT FOUND')
assert size_d is not None, 'ProblemSizes not found in BenchmarkFinalParameters'
size_d['ProblemSizes'] = [{'Exact': [512, 2048, 2048]}, {'Exact': [640, 2048, 2048]},
                          {'Exact': [768, 2048, 2048]}, {'Exact': [896, 2048, 2048]},
                          {'Exact': [1024, 2048, 2048]}]
fork_d['ForkParameters'] = [
    {'ThreadTile': [[8,8],[16,8],[8,16],[16,16],[32,8],[8,32],[32,16],[16,32]]},
    {'WorkGroup': [[16,8,1],[8,16,1],[16,16,1],[32,8,1],[8,32,1],[32,16,1]]},
    {'DepthU': [8,16,32]},
    {'PrefetchGlobalRead': [True, False]},
    {'KernelLanguage': ['Assembly']},
    {'EdgeType': ['ShiftPtr']},
]
yaml.safe_dump(d, open('~/joe-link/gap-probe/tune-smoke/sweepband2.yaml','w'), default_flow_style=False)
print('WROTE sweepband2.yaml')
EOF""", 120)
print(out, flush=True)
if "WROTE" not in out:
    print("SWEEP_FAILED yaml-build", flush=True)
    raise SystemExit(20)

print("PROGRESS label=sweep-band2 done=0 total=2 value=benchmarking-5-sizes", flush=True)
run("rm -rf sweep-band2-out", 60, cwd=SMOKE)
T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"
rc, out = run_watched(f"python3 {T} sweepband2.yaml sweep-band2-out --arch gfx1201 --prebuilt-client {CLIENT}", "sweep-band2.log", 5400, cwd=SMOKE, env_extra={"PYTHONPATH": PYLIBS})
print(out[-2000:], flush=True)
print("sweep rc:", rc, flush=True)

print("PROGRESS label=sweep-band2 done=1 total=2 value=collect-best-per-size", flush=True)
rc, out = run("""python3 - <<'EOF'
import csv, glob
best = {}
counts = {}
for f in glob.glob('sweep-band2-out/1_BenchmarkProblems/*/Data/00_Final.csv'):
    rdr = csv.reader(open(f))
    hdr = next(rdr)
    for row in rdr:
        if not row or len(row) < 13:
            continue
        m = int(row[1])
        for name, val in zip(hdr[12:], row[12:]):
            try:
                g = float(val)
            except Exception:
                continue
            counts[m] = counts.get(m, 0) + 1
            if m not in best or g > best[m][0]:
                best[m] = (g, name)
for m in sorted(best):
    g, n = best[m]
    print(f"BEST M={m} {g:.1f} GFLOPS n={counts[m]} sol={n}")
print(f"SIZES {sorted(best.keys())}")
EOF""", 120, cwd=SMOKE)
print(out, flush=True)
if "SIZES" not in out:
    print("SWEEP_FAILED no-results", flush=True)
    raise SystemExit(21)
print("DONE_SWEEP_BAND2", flush=True)
