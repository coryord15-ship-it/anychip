#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("sed -n '1,66p' $HOME/hip-kernel/b5/b8x2_lib_b5.cpp; echo ====225-300====; sed -n '225,300p' $HOME/hip-kernel/b5/b8x2_lib_b5.cpp")
print("[done]", flush=True)
