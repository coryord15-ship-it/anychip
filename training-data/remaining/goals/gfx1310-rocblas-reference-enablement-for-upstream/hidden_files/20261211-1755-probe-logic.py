import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
SP = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"
print("=== Common.py 2160-2240:", flush=True)
print(run(f"sed -n '2160,2240p' {SP}/Common.py")[:3400], flush=True)
print("DONE_PROBE_LOGIC", flush=True)
