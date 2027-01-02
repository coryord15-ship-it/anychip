import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("=== installed rocBLAS Tensile library files (gfx11/12):", flush=True)
print(run("ls /opt/rocm-7.2.4/lib/rocblas/library/ 2>/dev/null | grep -iE 'gfx1[12]' | head -12; ls /opt/rocm-7.2.4/lib/rocblas/library/ 2>/dev/null | wc -l")[:800], flush=True)
L = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
print("=== hip dir sample arch line:", flush=True)
print(run(f"f=$(find {L}/hip -type f | head -1); echo $f; grep -m2 -iE 'gfx|architecture' \"$f\"")[:600], flush=True)
print("=== navi31 sample file arch/device lines:", flush=True)
print(run(f"f=$(find {L}/navi31 -type f | head -1); echo $f; grep -n -m4 -E 'gfx1100|Device|CUCount|Architecture' \"$f\"")[:800], flush=True)
print("DONE_LOGIC_DECIDE", flush=True)
