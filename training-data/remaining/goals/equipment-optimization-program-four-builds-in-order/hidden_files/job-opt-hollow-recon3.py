#!/usr/bin/env python3
import subprocess, json
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=60); return (r.stdout+r.stderr).strip()
print("HEAD", run("git -C ~/src/rocm-libraries rev-parse HEAD"))
print("LTHEAD", run("git -C ~/src/rocm-libraries-1010lt rev-parse HEAD 2>/dev/null; ls ~/src/rocm-libraries-1010lt/projects 2>/dev/null | head -20"))
for f in ["opt-hollow-phases.json","opt-plan-phases.json"]:
    d=json.load(open(f"~/joe-link/{f}"))
    print(f, json.dumps(d)[:2500])
print("ROCBLAS_INSTALL", run("ls ~/rocblas-gfx1010-install; ls ~/rocblas-gfx1010-install/lib | head"))
print("[done] recon3")
