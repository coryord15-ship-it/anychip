#!/usr/bin/env python3
import os, subprocess
os.nice(10)
WORK = "~/hunt-picks"
def run(cmd, env=None, timeout=300):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, cwd=WORK)
    return ((p.stdout or "") + (p.stderr or "")).strip()

print(run("grep -rn 'get_solutions\\|solution' /opt/rocm/include/rocblas/*.h /opt/rocm/include/rocblas/internal/*.h 2>/dev/null | head -30"))
print("SYMBOLS:", run("nm -D /opt/rocm/lib/librocblas.so | grep -i solution | head -20"))
print("ROCPROF TEST:")
print(run("rm -rf ~/hunt-picks/prof2048 && TENSILE_AUTO_GSU_ALGO=1 rocprofv3 --kernel-trace --output-directory ~/hunt-picks/prof2048 --output-file kt -- ./roc_gemm 2048 2048 2048 N N 3 1 0 2>&1 | tail -3; ls ~/hunt-picks/prof2048/ 2>/dev/null; grep -a -o 'Cijk_[A-Za-z0-9_]*' ~/hunt-picks/prof2048/* 2>/dev/null | sort -u | head -10", timeout=600)[:2500])
print("APIDIAG DONE")
