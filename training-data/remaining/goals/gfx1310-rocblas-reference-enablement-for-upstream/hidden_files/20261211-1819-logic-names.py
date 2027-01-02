import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
L = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
print("=== files/dirs named *gfx120*:", flush=True)
print(run(f"find {L} -name '*gfx120*' | head -8; find {L} -name '*gfx120*' | wc -l", timeout=110)[:900], flush=True)
print("=== files/dirs named *gfx12* (broader):", flush=True)
print(run(f"find {L} -name '*gfx12*' | head -8; find {L} -name '*gfx12*' | wc -l", timeout=110)[:900], flush=True)
print("DONE_LOGIC_NAMES", flush=True)
