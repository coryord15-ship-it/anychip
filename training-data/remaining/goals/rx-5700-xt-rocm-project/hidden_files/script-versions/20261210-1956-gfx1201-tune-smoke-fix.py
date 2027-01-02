#!/usr/bin/env python3
"""gfx1201 tuning pivot, smoke run FIXED: ONE shape (M=1024, N=2048, K=2048, FP16 NN),
tiny fork (1 candidate) through Tensile's benchmark client on gfx1201.
Proves config -> client build -> kernel compile -> GPU benchmark end to end
before the full band sweep. Default pick for this shape measured 35.07 TF.

FIX vs 20261210-1950 run (job 20261210-194837, finished in 5s with NO benchmark):
Tensile rejected `Exact: [1024, 2048, 1, 2048]` with
"ExactSize [1024, 2048, 1, 2048] doesn't match indices of ProblemType
Cij_Aik_Bkj_HB, totalIndices=3" -- the stray `1` was a batch dim, but
Batched is False so the problem has 3 indices [M, N, K], not 4.
This version uses Exact: [1024, 2048, 2048] and FAILS LOUDLY (SMOKE_FAILED)
if Tensile rejects the config or no benchmark CSV appears, so a 5-second
no-op can never again look like a submitted run.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe/tune-smoke"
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

def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=WORK)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

print("=== ENV ===", flush=True)
rc, out = run("rocminfo 2>/dev/null | grep -A1 'Name:' | grep -i 'gfx1201\\|Marketing' | head -4; date", 60)
print(out, flush=True)

with open(os.path.join(WORK, "smoke.yaml"), "w") as f:
    f.write(CONFIG)

print("PROGRESS label=tensile-smoke done=0 total=2 value=client-build-cpu-phase", flush=True)
T = "~/src/rocm-libraries/shared/tensile/Tensile/bin/Tensile"
rc, out = run(f"python3 {T} smoke.yaml out --arch gfx1201 2>&1 | tail -80", 3300)
print(out[-6000:], flush=True)
print("rc:", rc, flush=True)
if "doesn't match indices" in out or "ExactSize" in out:
    print("SMOKE_FAILED config-rejected-by-tensile", flush=True)
    raise SystemExit(2)

print("PROGRESS label=results done=1 total=2 value=collect", flush=True)
rc, out = run("find out -name '*.csv' | head -20; echo ---; grep -ri '1024' out --include='*.csv' 2>/dev/null | head -10; echo ---; ls -la out 2>/dev/null | head", 120)
print(out, flush=True)
if ".csv" not in out:
    print("SMOKE_FAILED no-benchmark-csv-produced", flush=True)
    raise SystemExit(3)
print("DONE_TUNE_SMOKE", flush=True)
