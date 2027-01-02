#!/usr/bin/env python3
"""Hook recon 3 (read-only): just the installed hipblaslt library dir
listing and where HIPBLASLT_TENSILE_LIBPATH is consumed.
"""
import subprocess, os

def run(cmd, timeout=300):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print(run("find /opt/rocm/lib/hipblaslt -maxdepth 3 | head -40; echo ---; find /opt/rocm/lib/hipblaslt -iname '*gfx1201*' | head -20"), flush=True)
print(run("grep -rn 'HIPBLASLT_TENSILE_LIBPATH' ~/src/rocm-libraries/projects/hipblaslt/library/src --include=*.cpp --include=*.hpp | head -10"), flush=True)
print("DONE_HOOK_RECON3", flush=True)
