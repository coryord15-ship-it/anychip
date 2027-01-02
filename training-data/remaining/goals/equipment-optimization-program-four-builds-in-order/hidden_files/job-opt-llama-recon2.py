#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return f"ERR {e}"
out(run("D=~/src/llama.cpp; echo $D; git -C $D log --oneline -5; git -C $D rev-parse HEAD; git -C $D status --short | head -30; echo ---BUILDS---; ls -d $D/build* 2>/dev/null; for b in $D/build*; do echo \"== $b\"; ls $b/bin 2>/dev/null | head -30; grep -E 'GGML_HIP|AMDGPU|HIP_ARCH|CMAKE_BUILD_TYPE|GGML_CUDA' $b/CMakeCache.txt 2>/dev/null | head -20; done"))
out("===HIPDIR===")
out(run("ls ~/src/llama.cpp/ggml/src/ggml-hip/; echo ---; ls ~/hip-kernel/; ls ~/hip-kernel/b5/*.cpp; wc -l ~/hip-kernel/b5/b8x2_lib_b5.cpp ~/src/llama.cpp/ggml/src/ggml-hip/*.cu ~/src/llama.cpp/ggml/src/ggml-hip/*.cuh 2>/dev/null"))
out("===PHASES===")
out(run("cat ~/joe-link/opt-llama-phases.json; echo; cat ~/joe-link/opt-plan-phases.json"))
print("[done] recon2", flush=True)
