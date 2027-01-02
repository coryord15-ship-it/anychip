import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("grep -aB6 -A25 'FAILED:' ~/src/rocblas-gfx1310-build/build3.log | head -60"), flush=True)
print("DONE_TENSILE_ERR", flush=True)
