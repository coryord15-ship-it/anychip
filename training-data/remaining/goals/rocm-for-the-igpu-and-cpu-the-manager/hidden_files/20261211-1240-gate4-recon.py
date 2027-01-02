#!/usr/bin/env python3
"""Gate-4 recon: (1) the exact crash text from the 4c
server log; (2) the current supports_op MUL_MAT_ID region
in the patched source; (3) where resolve_fused_ops lives.
Read-only - no edits, no runs."""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SRC = "~/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"

def run(cmd, timeout=60):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

rc, out = run(f"grep -av TensileLibrary {WORK}/stage4c-server.log | grep -aiE 'assert|error|abort|GGML|reserve|fused' | head -20", 30)
print("CRASH_LINES:\n" + out[:1800], flush=True)
rc, out = run(f"grep -av TensileLibrary {WORK}/stage4c-server.log | tail -10", 30)
print("LOG_TAIL:\n" + out[:1200], flush=True)
rc, out = run(f"grep -n 'GGML_OP_MUL_MAT_ID' {SRC} | head -8", 30)
print("MUL_MAT_ID_SITES: " + out.replace("\n", " | "), flush=True)
rc, out = run(f"sed -n '4240,4300p' {SRC}", 30)
print("SUPPORTS_OP_REGION:\n" + out[:2600], flush=True)
rc, out = run(f"grep -rn 'resolve_fused_ops' ~/src/llama.cpp/ggml/src/ | head -5", 30)
print("RESOLVE_FUSED_SITES: " + out.replace("\n", " | ")[:500], flush=True)
print("DONE_GATE4_RECON", flush=True)
