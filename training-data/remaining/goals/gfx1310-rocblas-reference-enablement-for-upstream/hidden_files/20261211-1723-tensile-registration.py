import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
T = "~/src/rocm-libraries-1310/shared/tensile/Tensile"
print("=== files mentioning gfx1201:", flush=True)
print(run(f"grep -rln 'gfx1201' {T}/*.py | head -10"), flush=True)
print("=== (12,0,1) tuple sites:", flush=True)
print(run(f"grep -rn '(12, *0, *1)' {T}/*.py | head -12"), flush=True)
print("=== SupportedISA definition:", flush=True)
print(run(f"grep -rn 'SupportedISA' {T}/Common.py | head -8"), flush=True)
print("DONE_TENSILE_REG", flush=True)
