#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("grep -rn 'hipconv' ~/src/rocm-libraries/projects/miopen/src/CMakeLists.txt | head -20; grep -rn 'HIPCONV\\|hipconv' ~/src/rocm-libraries/projects/miopen/CMakeLists.txt | head -20"))
print("[done] hc6")
