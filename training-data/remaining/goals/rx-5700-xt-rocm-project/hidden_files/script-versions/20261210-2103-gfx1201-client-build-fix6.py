#!/usr/bin/env python3
"""gfx1201 client build, FIX 6.
Fix 5 was KILLED by the agent's 10-minute stall watchdog during compile:
the script sent all build output to a log file and printed nothing for
the whole build, so a healthy compile looked stalled. Fix 6 runs each
long phase in the background and prints a heartbeat (elapsed + last log
line) every 45s. Otherwise identical to fix 5: next-cmake configured
directly with GPU_TARGETS=gfx1201 and AMD's compilers, client staged,
M=1024 smoke in the same job.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
PYLIBS = "~/joe-link/gap-probe/pylibs"
SRC = "~/src/rocm-libraries/shared/tensile/next-cmake"
BUILD = "~/joe-link/gap-probe/client-build"
SMOKE = "~/joe-link/gap-probe/tune-smoke"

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
    """Run cmd in background -> log file; heartbeat every 45s; return rc."""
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
        return -99, f"WATCHED TIMEOUT after {timeout_s}s"
    with open(rcpath) as f:
        rc = int(f.read().strip())
    with open(logpath) as f:
        content = f.read()
    return rc, content

print("=== configure (GPU_TARGETS=gfx1201, amdclang) ===", flush=True)
run(f"rm -rf {BUILD}", 60)
rc, out = run_watched(f"cmake -S {SRC} -B {BUILD} -DGPU_TARGETS=gfx1201 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ -DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++", "cfg.log", 900)
print(out[-1500:], flush=True)
print("configure rc:", rc, flush=True)
if rc != 0:
    print("CLIENT_BUILD_FAILED configure", flush=True)
    raise SystemExit(10)

print("PROGRESS label=client-build done=0 total=3 value=compiling", flush=True)
rc, out = run_watched(f"cmake --build {BUILD} -j 8", "build.log", 3300)
print(out[-1500:], flush=True)
print("build rc:", rc, flush=True)
if rc != 0:
    print("CLIENT_BUILD_FAILED build", flush=True)
    raise SystemExit(11)

rc, out = run(f"find {BUILD} -name 'tensile-client' -type f | head -3", 60)
print("client:", out, flush=True)
client = out.strip().splitlines()[0] if out.strip() else ""
if not client:
    print("CLIENT_BUILD_FAILED binary-missing", flush=True)
    raise SystemExit(12)

print("PROGRESS label=client-build done=1 total=3 value=staging-and-smoke", flush=True)
rc, out = run(f"mkdir -p {SMOKE}/build/client && cp {client} {SMOKE}/build/client/tensile-client && ls -la {SMOKE}/build/client/", 60)
print(out, flush=True)

run("rm -rf out", 60, cwd=SMOKE)
T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"
rc, out = run_watched(f"python3 {T} smoke.yaml out --arch gfx1201 --prebuilt-client {SMOKE}/build/client/tensile-client", "smoke.log", 3300, cwd=SMOKE, env_extra={"PYTHONPATH": PYLIBS})
print(out[-4000:], flush=True)
print("smoke rc:", rc, flush=True)

print("PROGRESS label=smoke done=2 total=3 value=collect", flush=True)
rc, out = run("find out -name '*.csv' | head; grep -ri '1024' out --include='*.csv' 2>/dev/null | head -5", 120, cwd=SMOKE)
print(out, flush=True)
if ".csv" not in out:
    print("SMOKE_FAILED no-benchmark-csv-produced", flush=True)
    raise SystemExit(14)
print("DONE_FIX6_SMOKE_OK", flush=True)
