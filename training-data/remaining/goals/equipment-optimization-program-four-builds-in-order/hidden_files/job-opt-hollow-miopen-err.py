#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("grep -m3 -B6 -A10 'error:' ~/hollow-libs/miopen-build.log | tail -60; sed -n '470,500p' ~/src/rocm-libraries/projects/miopen/src/hipconv/src/arch/cdna4/bunnies_cdna4.hpp"))
print("[done] miopen-err")
