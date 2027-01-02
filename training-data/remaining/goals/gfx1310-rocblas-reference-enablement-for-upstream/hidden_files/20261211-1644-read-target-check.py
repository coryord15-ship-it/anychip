import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("sed -n '120,175p' ~/src/rocm-libraries/projects/rocblas/CMakeLists.txt"), flush=True)
print("===GREP Unsupported target:", flush=True)
print(run("grep -rn 'Unsupported target' ~/src/rocm-libraries/projects/rocblas/ /opt/rocm-7.2.4/share/rocm/cmake/ /opt/rocm-7.2.4/lib/cmake/ 2>/dev/null | head -6"), flush=True)
print("DONE_READ_CHECK", flush=True)
