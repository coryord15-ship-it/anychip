#!/usr/bin/env python3
"""Check how Tensile example configs write Exact problem sizes for non-batched GEMM."""
import subprocess, os
T = "~/src/rocm-libraries/shared/tensile"
def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout + r.stderr
    except Exception as e:
        return f"ERR {e}"
print(run(f"grep -rn -A2 'Exact:' {T}/Tensile/Configs 2>/dev/null | head -40"))
print("---EXAMPLES---")
print(run(f"find {T} -name '*.yaml' -path '*[Ee]xample*' 2>/dev/null | head; grep -rln 'ProblemSizes' {T}/Tensile --include='*.yaml' 2>/dev/null | head -10"))
print("---ONE-EXAMPLE---")
print(run(f"grep -rn -B2 -A3 'Exact:' {T}/Tensile/Tests 2>/dev/null | head -30"))
print("DONE_EXACT_CHECK")
