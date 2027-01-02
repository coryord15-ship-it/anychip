import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("=== msg source:", flush=True)
print(run("grep -rn 'No requested architecture' ~/src/rocm-libraries-1310/ 2>/dev/null | head -3"), flush=True)
print("=== version sources:", flush=True)
print(run("ls -la ~/rocm-staging-root/.info 2>&1 | head -2; cat /opt/rocm-7.2.4/.info/version 2>/dev/null; ls ~/src/rocblas-gfx1310-build/Tensile 2>/dev/null | head; grep -a 'TensileCreateLibrary' ~/src/rocblas-gfx1310-build/build3.log | head -3"), flush=True)
print("DONE_TENSILE_SRC", flush=True)
