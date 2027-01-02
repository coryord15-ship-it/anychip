#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("grep -n '__global__\\|gemv\\|v4_ldg\\|b8x2_linear\\|quantize' $HOME/hip-kernel/b5/b8x2_lib_b5.cpp | head -60")
print("[done]", flush=True)
