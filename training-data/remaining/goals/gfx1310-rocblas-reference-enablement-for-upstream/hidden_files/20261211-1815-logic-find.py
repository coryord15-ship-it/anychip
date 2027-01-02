import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
L = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
print("=== all top-level dirs:", flush=True)
print(run(f"ls {L}")[:900], flush=True)
print("=== files with Architecture gfx1201:", flush=True)
print(run(f"grep -rl 'Architecture: gfx1201' {L} | head -6; grep -rl 'Architecture: gfx1201' {L} | wc -l", timeout=110)[:800], flush=True)
print("DONE_LOGIC_FIND", flush=True)
