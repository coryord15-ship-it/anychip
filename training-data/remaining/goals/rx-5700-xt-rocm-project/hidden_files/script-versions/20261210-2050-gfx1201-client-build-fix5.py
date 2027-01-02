#!/usr/bin/env python3
"""gfx1201 client build, FIX 5: configure next-cmake DIRECTLY with
-DGPU_TARGETS=gfx1201 in a fresh dir (invoke's gpu_targets never reached
the CMake cache; empty/all pulls the default arch list incl. gfx1170,
which this clang rejects). Real exit codes via log files, loud gates.
On success: stage tensile-client where Tensile looks and run the
M=1024 smoke in the same job.
"""
import subprocess, os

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

print("=== configure (GPU_TARGETS=gfx1201) ===", flush=True)
run(f"rm -rf {BUILD}", 60)
rc, out = run(f"cmake -S {SRC} -B {BUILD} -DGPU_TARGETS=gfx1201 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ -DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ > cfg.log 2>&1; echo RC=$?; grep -i 'GPU targets\\|gfx' cfg.log | head -8; tail -5 cfg.log", 600)
print(out, flush=True)
if "RC=0" not in out:
    print("CLIENT_BUILD_FAILED configure", flush=True)
    raise SystemExit(10)

print("PROGRESS label=client-build done=0 total=3 value=compiling", flush=True)
rc, out = run(f"cmake --build {BUILD} -j 8 > build.log 2>&1; echo RC=$?; tail -6 build.log", 3300)
print(out, flush=True)
if "RC=0" not in out:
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

# smoke: same config as fix2 (Exact [1024, 2048, 2048]), msgpack on PYTHONPATH
CONFIG = open(f"{SMOKE}/smoke.yaml").read() if os.path.exists(f"{SMOKE}/smoke.yaml") else None
if CONFIG is None:
    print("CLIENT_BUILD_FAILED smoke-config-missing", flush=True)
    raise SystemExit(13)
run("rm -rf out", 60, cwd=SMOKE)
T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"
rc, out = run(f"python3 {T} smoke.yaml out --arch gfx1201 --prebuilt-client {SMOKE}/build/client/tensile-client > smoke.log 2>&1; echo RC=$?; tail -40 smoke.log", 3300, cwd=SMOKE, env_extra={"PYTHONPATH": PYLIBS})
print(out[-5000:], flush=True)

print("PROGRESS label=smoke done=2 total=3 value=collect", flush=True)
rc, out = run("find out -name '*.csv' | head; grep -ri '1024' out --include='*.csv' 2>/dev/null | head -5", 120, cwd=SMOKE)
print(out, flush=True)
if ".csv" not in out:
    print("SMOKE_FAILED no-benchmark-csv-produced", flush=True)
    raise SystemExit(14)
print("DONE_FIX4B_SMOKE_OK", flush=True)
