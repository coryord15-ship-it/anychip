#!/usr/bin/env python3
"""Hook recon 2 (read-only, focused): the installed logic files for
gfx1201, how tensile_host.cpp builds the logic path, and the full
env-var list from rocblaslt_secure_env.hpp.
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

print(run("find /opt/rocm/lib/hipblaslt -type f | head -30; echo ---; du -sh /opt/rocm/lib/hipblaslt 2>/dev/null"), flush=True)
SRC = "~/src/rocm-libraries/projects/hipblaslt/library/src/amd_detail/rocblaslt/src"
print(run(f"grep -nE 'getenv|logic|Logic|\\.yaml|\\.dat|path' {SRC}/tensile_host.cpp | head -50"), flush=True)
print(run(f"cat {SRC}/include/rocblaslt_secure_env.hpp | head -80"), flush=True)
print("DONE_HOOK_RECON2", flush=True)
