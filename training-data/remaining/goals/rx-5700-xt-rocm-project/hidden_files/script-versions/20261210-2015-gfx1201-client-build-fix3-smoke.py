#!/usr/bin/env python3
"""gfx1201 tuning, FIX 3: build the Tensile benchmark client for gfx1201 ONLY,
then immediately run the one-shape smoke so the GPU actually benchmarks.

Why: job 20261210-200731 (client build) reported state=done but its CMake
configure FAILED with "Could NOT find GTest" -- and the script printed
rc: 0 because it captured `tail`'s exit code, not invoke's. No client
binary was ever produced, so fix-2's smoke could not run.
Fixes in this job:
  1. Install libgtest-dev and build+install the gtest static libs if missing.
  2. Build the client with --gpu-targets=gfx1201 (single target, not all 30).
  3. Capture the REAL return code (output to a file, no pipe for rc).
  4. Verify the binary exists; FAIL LOUD if not (no silent done).
  5. Copy the binary to the smoke dir's build/client/ (where Tensile looks
     for it) and run the fix-2 one-shape smoke (M=1024) in the same job.
"""
import subprocess, os, sys

WORK = "~/joe-link/gap-probe"
SMOKE = "~/joe-link/gap-probe/tune-smoke"
PYLIBS = "~/joe-link/gap-probe/pylibs"
TDIR = "~/src/rocm-libraries/shared/tensile"
os.makedirs(SMOKE, exist_ok=True)

def run(cmd, timeout=300, cwd=WORK, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

def fail(msg):
    print(f"CLIENT_BUILD_FAILED {msg}", flush=True)
    raise SystemExit(2)

print("=== STEP 0: gtest ===", flush=True)
rc, out = run("find /usr/local/lib /usr/lib/x86_64-linux-gnu /usr/lib -name 'libgtest*.a' 2>/dev/null | head", 60)
print(out, flush=True)
if "libgtest" not in out:
    print("gtest libs missing; installing libgtest-dev and building", flush=True)
    rc, out = run("sudo apt-get update -qq 2>&1 | tail -2; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y libgtest-dev 2>&1 | tail -3", 600)
    print(out, flush=True)
    rc, out = run("ls /usr/src/googletest 2>/dev/null; sudo cmake -S /usr/src/googletest -B /tmp/gtest-build -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -3 && sudo cmake --build /tmp/gtest-build -j 2>&1 | tail -3 && sudo cmake --install /tmp/gtest-build 2>&1 | tail -5", 900)
    print(out, flush=True)
    rc, out = run("find /usr/local/lib /usr/lib/x86_64-linux-gnu -name 'libgtest*.a' 2>/dev/null | head", 60)
    print(out, flush=True)
    if "libgtest" not in out:
        fail("gtest-still-missing-after-install")
else:
    print("gtest libs present, skipping install", flush=True)

print("=== STEP 1: build client, gfx1201 only ===", flush=True)
rc, out = run("python3 -m invoke build-client --help 2>&1 | head -20", 120, cwd=TDIR, env_extra={"PYTHONPATH": PYLIBS})
print(out, flush=True)
flags = "--gpu-targets=gfx1201" if "gpu-targets" in out or "gpu_targets" in out else ""
print(f"using flags: [{flags}]", flush=True)
rc, out = run(f"python3 -m invoke build-client {flags} > ~/joe-link/gap-probe/build-client.log 2>&1; echo INVOKE_RC=$?", 2400, cwd=TDIR, env_extra={"PYTHONPATH": PYLIBS})
print(out[-3000:], flush=True)
rc2, tail = run("tail -40 ~/joe-link/gap-probe/build-client.log", 60)
print(tail, flush=True)
if "INVOKE_RC=0" not in out:
    fail("invoke-build-client-nonzero-rc")

rc, out = run("find ~/src/rocm-libraries/shared/tensile/build/client -maxdepth 1 -name 'tensile-client' -type f 2>/dev/null; ls -la ~/src/rocm-libraries/shared/tensile/build/client/tensile-client 2>/dev/null", 60)
print("client binary:", out, flush=True)
if "tensile-client" not in out:
    fail("binary-not-produced-despite-rc0")

print("=== STEP 2: stage binary where Tensile looks for it ===", flush=True)
rc, out = run("mkdir -p ~/joe-link/gap-probe/tune-smoke/build/client && cp ~/src/rocm-libraries/shared/tensile/build/client/tensile-client ~/joe-link/gap-probe/tune-smoke/build/client/tensile-client && ls -la ~/joe-link/gap-probe/tune-smoke/build/client/", 60)
print(out, flush=True)

print("=== STEP 3: smoke, one shape M=1024 ===", flush=True)
CONFIG = """GlobalParameters:
  MinimumRequiredVersion: 4.2.0
  CMakeBuildType: Release
  PrintLevel: 2
  ForceRedoBenchmarkProblems: True
  ForceRedoLibraryLogic: True
  ForceRedoLibraryClient: True
  EnqueuesPerSync: 1
  SyncsPerBenchmark: 3
  NumElementsToValidate: -1
  ValidationMaxToPrint: 4
  KernelTime: True
  ArchitectureName: gfx1201

BenchmarkProblems:
  - - OperationType: GEMM
      DataType: h
      DestDataType: h
      TransposeA: False
      TransposeB: False
      UseBeta: True
      Batched: False
    - InitialSolutionParameters:
      BenchmarkCommonParameters:
        - LoopTail: [True]
        - EdgeType: ["ShiftPtr"]
        - KernelLanguage: ["Assembly"]
      ForkParameters:
        - ThreadTile:
          - [ 8, 8 ]
        - WorkGroup:
          - [ 16, 8, 1 ]
        - DepthU: [8]
        - VectorWidth: [-1]
        - GlobalSplitU: [1]
        - PrefetchGlobalRead: [True]
        - PrefetchLocalRead: [False]
      BenchmarkForkParameters:
      JoinParameters:
      BenchmarkJoinParameters:
      BenchmarkFinalParameters:
        - ProblemSizes:
          - Exact: [1024, 2048, 2048]
"""
run("rm -rf out", 60, cwd=SMOKE)
with open(os.path.join(SMOKE, "smoke.yaml"), "w") as f:
    f.write(CONFIG)
T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"
rc, out = run(f"python3 {T} smoke.yaml out > ~/joe-link/gap-probe/smoke3.log 2>&1; echo TENSILE_RC=$?", 3300, cwd=SMOKE, env_extra={"PYTHONPATH": PYLIBS})
print(out[-2000:], flush=True)
rc2, tail = run("tail -60 ~/joe-link/gap-probe/smoke3.log", 60)
print(tail, flush=True)
if "TENSILE_RC=0" not in out:
    print("SMOKE_FAILED tensile-nonzero-rc", flush=True)
    raise SystemExit(3)
rc, out = run("find out -name '*.csv' | head -20; echo ---; grep -ri '1024' out --include='*.csv' 2>/dev/null | head -10; echo ---; ls -la out 2>/dev/null | head", 120, cwd=SMOKE)
print(out, flush=True)
if ".csv" not in out:
    print("SMOKE_FAILED no-benchmark-csv-produced", flush=True)
    raise SystemExit(3)
print("DONE_TUNE_SMOKE client-built-and-benchmarked", flush=True)
