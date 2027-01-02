#!/usr/bin/env python3
"""Bypass step 4 recon (read-only): find how hipBLASLt locates its
gfx1201 Tensile logic, and whether an override hook exists (env var,
user dir, or side-copy + library path). No files outside the probe
dir are modified.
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

print(run("ls /opt/rocm/lib/ | grep -i hipblas; echo ---; find /opt/rocm -iname '*hipblaslt*' -maxdepth 4 2>/dev/null | head -20"), flush=True)
print(run("find /opt/rocm -path '*hipblaslt*' \\( -iname '*gfx1201*' -o -iname '*TensileLogic*' \\) 2>/dev/null | head -20"), flush=True)
print(run("ls ~/src/rocm-libraries/projects/ 2>/dev/null | head; ls ~/src/rocm-libraries/projects/hipblaslt 2>/dev/null | head"), flush=True)
print(run("grep -rniE 'getenv|env var|environment' ~/src/rocm-libraries/projects/hipblaslt/library/src --include=*.cpp --include=*.hpp -l 2>/dev/null | head -10"), flush=True)
print(run("grep -rn 'TENSILE_LOGIC\\|LOGIC_FILE\\|TensileLogic' ~/src/rocm-libraries/projects/hipblaslt/library/src 2>/dev/null | head -20"), flush=True)
print(run("grep -rn 'getenv' ~/src/rocm-libraries/projects/hipblaslt/library/src 2>/dev/null | head -20"), flush=True)
print(run("grep -rn 'getenv' ~/src/rocm-libraries/shared/tensile/Tensile/Source/lib 2>/dev/null | head -10; grep -rln 'HIPBLASLT' ~/src/rocm-libraries/projects/hipblaslt/library/src 2>/dev/null | head -5"), flush=True)
print("DONE_HOOK_RECON", flush=True)
