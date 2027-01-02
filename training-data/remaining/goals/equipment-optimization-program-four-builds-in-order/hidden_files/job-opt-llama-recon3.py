#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("D=$HOME/src/llama.cpp; git -C $D log --oneline -3; git -C $D rev-parse HEAD; git -C $D status --short | head -20; ls -d $D/build* ; for b in $D/build*; do echo \"BUILD $b\"; ls $b/bin 2>/dev/null | tr '\\n' ' '; echo; grep -E 'GGML_HIP:|AMDGPU_TARGETS|CMAKE_HIP_ARCH|GGML_HIP_' $b/CMakeCache.txt 2>/dev/null; done")
print("[done]", flush=True)
