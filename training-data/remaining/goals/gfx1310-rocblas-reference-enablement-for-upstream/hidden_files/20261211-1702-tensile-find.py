import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("=== error source:", flush=True)
print(run("grep -rn 'Unsupported GPU target' ~/src/rocm-libraries-1310/ 2>/dev/null | head -5"), flush=True)
print("=== configure log context:", flush=True)
print(run("grep -aB4 -A6 'Unsupported GPU target' ~/src/rocblas-gfx1310-build/configure.log | head -30"), flush=True)
print("=== tensile dirs:", flush=True)
print(run("ls -d ~/src/rocm-libraries-1310/shared/tensile* ~/src/rocm-libraries-1310/projects/rocblas/library/src/*ensile* 2>/dev/null; find ~/src/rocm-libraries-1310 -maxdepth 4 -iname '*tensile*' -type d 2>/dev/null | head -8"), flush=True)
print("DONE_TENSILE_FIND", flush=True)
