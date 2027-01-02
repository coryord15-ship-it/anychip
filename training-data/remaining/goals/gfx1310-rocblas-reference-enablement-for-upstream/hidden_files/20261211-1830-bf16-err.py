import subprocess
def run(cmd, timeout=90):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
BD = "~/src/rocblas-gfx1310-build"
print("=== build5 error block:", flush=True)
print(run(f"grep -an -B2 -A6 '__ocml_log' {BD}/build5.log | head -40")[:2200], flush=True)
print("=== which amd_hip_bf16.h:", flush=True)
print(run(f"grep -an 'amd_hip_bf16.h' {BD}/build5.log | head -3")[:400], flush=True)
print("DONE_BF16_ERR", flush=True)
