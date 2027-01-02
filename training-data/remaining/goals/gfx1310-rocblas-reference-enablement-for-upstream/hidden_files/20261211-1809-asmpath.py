import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
SP = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"
print("=== Common.py 2110-2145:", flush=True)
print(run(f"sed -n '2110,2145p' {SP}/Common.py")[:1600], flush=True)
print("=== Common.py 2650-2675:", flush=True)
print(run(f"sed -n '2650,2675p' {SP}/Common.py")[:1300], flush=True)
print("=== TensileCreateLibrary assembler args:", flush=True)
print(run(f"grep -n 'ssembler' {SP}/TensileCreateLibrary.py | head -8")[:700], flush=True)
print("DONE_ASMPATH", flush=True)
