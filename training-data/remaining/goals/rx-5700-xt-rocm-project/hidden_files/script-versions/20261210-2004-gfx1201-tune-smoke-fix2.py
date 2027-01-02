#!/usr/bin/env python3
"""gfx1201 tuning smoke, FIX 2.
Fix 1 (job 20261210-195707) got past the config: the candidate kernel
COMPILED for gfx1201 in ~9s, then Tensile crashed writing the library:
LibraryIO.writeMsgPack -> NameError: name 'msgpack' is not defined.
msgpack exists on this box only in ~/joe-link/gap-probe/pylibs and the
Tensile process never saw it. This run preflights the import under the
exact PYTHONPATH used for the Tensile call, exports that PYTHONPATH,
wipes the stale out/ dir so no old file can fake success, and keeps the
loud SMOKE_FAILED guards.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe/tune-smoke"
PYLIBS = "~/joe-link/gap-probe/pylibs"
os.makedirs(WORK, exist_ok=True)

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

def run(cmd, timeout=300, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=WORK, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

print("=== ENV ===", flush=True)
rc, out = run("rocminfo 2>/dev/null | grep -A1 'Name:' | grep -i 'gfx1201\\|Marketing' | head -4; date", 60)
print(out, flush=True)

print("=== PREFLIGHT msgpack under Tensile PYTHONPATH ===", flush=True)
rc, out = run("python3 -c 'import msgpack; print(\"msgpack\", msgpack.version)'", 60, {"PYTHONPATH": PYLIBS})
print(out, flush=True)
if "msgpack" not in out:
    print("SMOKE_FAILED preflight-msgpack-missing", flush=True)
    raise SystemExit(4)

run("rm -rf out", 60)
with open(os.path.join(WORK, "smoke.yaml"), "w") as f:
    f.write(CONFIG)

print("PROGRESS label=tensile-smoke done=0 total=2 value=client-build-cpu-phase", flush=True)
T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"
rc, out = run(f"python3 {T} smoke.yaml out --arch gfx1201 2>&1 | tail -80", 3300, {"PYTHONPATH": PYLIBS})
print(out[-6000:], flush=True)
print("rc:", rc, flush=True)
if "doesn't match indices" in out or "ExactSize" in out:
    print("SMOKE_FAILED config-rejected-by-tensile", flush=True)
    raise SystemExit(2)
if "msgpack" in out and "NameError" in out:
    print("SMOKE_FAILED msgpack-nameerror", flush=True)
    raise SystemExit(5)

print("PROGRESS label=results done=1 total=2 value=collect", flush=True)
rc, out = run("find out -name '*.csv' | head -20; echo ---; grep -ri '1024' out --include='*.csv' 2>/dev/null | head -10; echo ---; ls -la out 2>/dev/null | head", 120)
print(out, flush=True)
if ".csv" not in out:
    print("SMOKE_FAILED no-benchmark-csv-produced", flush=True)
    raise SystemExit(3)
print("DONE_TUNE_SMOKE", flush=True)
