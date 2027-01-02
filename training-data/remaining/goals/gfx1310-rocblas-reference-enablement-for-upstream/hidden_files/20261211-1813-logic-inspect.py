import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
L = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
print("=== top-level entries:", flush=True)
print(run(f"ls {L} | head -20; echo ...; ls {L} | wc -l")[:700], flush=True)
print("=== gfx1201 entries:", flush=True)
print(run(f"ls {L} | grep -i 'gfx1201' | head -10; ls {L} | grep -ci 'gfx1201'")[:700], flush=True)
print("=== gfx1310 entries (expect 0):", flush=True)
print(run(f"ls {L} | grep -ci 'gfx1310'")[:100], flush=True)
print("DONE_LOGIC_INSPECT", flush=True)
