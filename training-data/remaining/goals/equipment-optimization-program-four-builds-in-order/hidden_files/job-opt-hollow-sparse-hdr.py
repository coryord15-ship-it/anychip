#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("sed -n '780,900p' ~/src/rocm-libraries/projects/rocsparse/library/src/include/rocsparse_common.hpp"))
print("[done] sparse-hdr")
