#!/usr/bin/env python3
"""Fix 7: the full client build died in its TEST-kernel generation steps
(test-device-kernels, Error 1) — no compiler errors, no gfx1170. The
client binary may not need the tests. This job: (1) grep the root cause
near the first generation failure, (2) build ONLY the tensile-client
target with heartbeats, (3) if the binary appears, stage it and run the
M=1024 smoke in the same job.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
PYLIBS = "~/joe-link/gap-probe/pylibs"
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

print("=== root cause near first gen failure ===", flush=True)
rc, out = run("""grep -a -n 'Traceback\\|FAILED\\|No such file\\|not found\\|Permission' build.log | head -10; echo ---TARGETS---; cmake --build ~/joe-link/gap-probe/client-build --target help 2>/dev/null | grep -i 'client\\|device' | head -10""", 240)
print(out, flush=True)

print("PROGRESS label=client-target done=0 total=3 value=building-client-only", flush=True)
rc, out = run_watched(f"cmake --build {BUILD} --target tensile-client -j 8", "build-client-only.log", 3300)
print(out[-1500:], flush=True)
print("client build rc:", rc, flush=True)

rc, out = run(f"find {BUILD} -name 'tensile-client' -type f | head -3", 60)
print("client:", out, flush=True)
client = out.strip().splitlines()[0] if out.strip() else ""
if not client:
    print("CLIENT_TARGET_FAILED binary-missing", flush=True)
    raise SystemExit(12)

print("PROGRESS label=client-target done=1 total=3 value=staging-and-smoke", flush=True)
run(f"mkdir -p {SMOKE}/build/client && cp {client} {SMOKE}/build/client/tensile-client", 60)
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
print("DONE_FIX7_SMOKE_OK", flush=True)
