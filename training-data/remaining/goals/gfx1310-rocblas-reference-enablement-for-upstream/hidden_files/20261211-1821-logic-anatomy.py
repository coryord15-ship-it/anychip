import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
L = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
print("=== file counts per top dir:", flush=True)
print(run(f"for d in {L}/*/; do echo \"$(basename $d): $(find $d -type f | wc -l)\"; done", timeout=110)[:900], flush=True)
print("=== navi31 sample names:", flush=True)
print(run(f"find {L}/navi31 -type f | head -5")[:600], flush=True)
f = run(f"find {L}/navi31 -type f | head -1")
print("=== sample file first lines:\n" + run(f"head -8 '{f}'")[:700], flush=True)
print("DONE_LOGIC_ANATOMY", flush=True)
