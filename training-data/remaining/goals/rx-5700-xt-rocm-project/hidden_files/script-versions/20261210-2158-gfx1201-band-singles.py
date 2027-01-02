#!/usr/bin/env python3
"""Band sizes, one Tensile run PER SIZE (the multi-size run depressed
every number — its 1024 cross-check read 16.4 vs the true ~29.7).
Sizes 512/640/768/896, round-2 fork grid, separate output dirs.
Stock picks: 512: 78.72, 640: 53.47, 768: 61.19, 896: 62.08 TF.
"""
import subprocess, os, time

PYLIBS = "~/joe-link/gap-probe/pylibs"
SMOKE = "~/joe-link/gap-probe/tune-smoke"
CLIENT = "~/joe-link/gap-probe/tune-smoke/build/client/tensile-client"
WORK = SMOKE
SIZES = [512, 640, 768, 896]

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

T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"

for idx, m in enumerate(SIZES):
    print(f"PROGRESS label=band-singles done={idx} total={len(SIZES)} value=M{m}", flush=True)
    rc, out = run("""python3 - <<'EOF'
import yaml, sys
m = int(sys.argv[1]) if len(sys.argv) > 1 else 0
EOF""", 30)
    # build per-size yaml
    build = (
        "python3 - <<'PYEOF'\n"
        "import yaml\n"
        "d = yaml.safe_load(open('~/joe-link/gap-probe/tune-smoke/smoke.yaml'))\n"
        "grp = d['BenchmarkProblems'][0]\n"
        "fork_d = next(x for x in grp if isinstance(x, dict) and 'ForkParameters' in x)\n"
        "bfp = fork_d.get('BenchmarkFinalParameters') or []\n"
        "size_d = next(x for x in bfp if isinstance(x, dict) and 'ProblemSizes' in x)\n"
        f"size_d['ProblemSizes'] = [{{'Exact': [{m}, 2048, 2048]}}]\n"
        "fork_d['ForkParameters'] = [\n"
        "    {'ThreadTile': [[8,8],[16,8],[8,16],[16,16],[32,8],[8,32],[32,16],[16,32]]},\n"
        "    {'WorkGroup': [[16,8,1],[8,16,1],[16,16,1],[32,8,1],[8,32,1],[32,16,1]]},\n"
        "    {'DepthU': [8,16,32]},\n"
        "    {'PrefetchGlobalRead': [True, False]},\n"
        "    {'KernelLanguage': ['Assembly']},\n"
        "    {'EdgeType': ['ShiftPtr']},\n"
        "]\n"
        f"yaml.safe_dump(d, open('~/joe-link/gap-probe/tune-smoke/band-{m}.yaml','w'), default_flow_style=False)\n"
        "print('WROTE')\n"
        "PYEOF"
    )
    rc, out = run(build, 120)
    print(out, flush=True)
    if "WROTE" not in out:
        print(f"BAND_FAILED yaml M={m}", flush=True)
        raise SystemExit(20)
    run(f"rm -rf band-{m}-out", 60, cwd=SMOKE)
    rc, out = run_watched(f"python3 {T} band-{m}.yaml band-{m}-out --arch gfx1201 --prebuilt-client {CLIENT}", f"band-{m}.log", 2400, cwd=SMOKE, env_extra={"PYTHONPATH": PYLIBS})
    print(f"M={m} tensile rc:", rc, flush=True)

print(f"PROGRESS label=band-singles done={len(SIZES)} total={len(SIZES)} value=collect", flush=True)
rc, out = run("""python3 - <<'EOF'
import csv, glob
for f in sorted(glob.glob('band-*-out/1_BenchmarkProblems/*/Data/00_Final.csv')):
    rdr = csv.reader(open(f))
    hdr = next(rdr)
    for row in rdr:
        if not row or len(row) < 13:
            continue
        m = int(row[1])
        vals = []
        for name, val in zip(hdr[12:], row[12:]):
            try:
                vals.append((float(val), name))
            except Exception:
                pass
        vals.sort(reverse=True)
        if vals:
            print(f"BEST M={m} {vals[0][0]:.1f} GFLOPS n={len(vals)} sol={vals[0][1]}")
EOF""", 120, cwd=SMOKE)
print(out, flush=True)
print("DONE_BAND_SINGLES", flush=True)
