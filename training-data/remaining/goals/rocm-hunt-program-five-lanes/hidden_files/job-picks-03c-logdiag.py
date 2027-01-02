#!/usr/bin/env python3
"""Lane 3: find a logging config that reveals the picked kernel/solution."""
import os, subprocess
os.nice(10)
WORK = "~/hunt-picks"
def run(cmd, env=None, timeout=300):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, cwd=WORK)
    return (p.stdout or "") + (p.stderr or "")

print("rocprof:", run("which rocprofv3 rocprof rocprofiler 2>/dev/null; ls /opt/rocm/bin | grep -i prof"))
for layer in ["1", "2", "4", "7"]:
    o = run(f"TENSILE_AUTO_GSU_ALGO=1 ROCBLAS_LAYER={layer} ./roc_gemm 2048 2048 2048 N N 3 1 0")
    lines = [l for l in o.splitlines() if "RESULT" not in l and "DEVICE" not in l and "rep_ms" not in l]
    print(f"--- LAYER={layer}: {len(lines)} extra lines ---")
    print("\n".join(lines[:12])[:1800])
o = run("TENSILE_AUTO_GSU_ALGO=1 ROCBLAS_LAYER=4 ROCBLAS_LOG_PROFILE_PATH=~/hunt-picks/prof.log ./roc_gemm 2048 2048 2048 N N 3 1 0; echo ===; head -c 1500 ~/hunt-picks/prof.log 2>/dev/null")
print("--- PROFILE_PATH file ---\n" + o[:1800])
o = run("TENSILE_AUTO_GSU_ALGO=1 ROCBLAS_LAYER=1 ROCBLAS_LOG_TRACE_PATH=~/hunt-picks/trace.log ./roc_gemm 2048 2048 2048 N N 3 1 0; echo ===; grep -a -iE 'solution|Cijk' ~/hunt-picks/trace.log 2>/dev/null | head -5; wc -c ~/hunt-picks/trace.log 2>/dev/null")
print("--- TRACE_PATH file ---\n" + o[:1800])
print("LOGDIAG DONE")
