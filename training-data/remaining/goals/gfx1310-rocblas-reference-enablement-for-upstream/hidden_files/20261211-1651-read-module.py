import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("=== find module copies:", flush=True)
print(run("find /opt/rocm-7.2.4 ~/rocm-staging-root ~/src/rocm-libraries-1310 -name 'ROCMCheckTargetIds.cmake' 2>/dev/null"), flush=True)
print("=== module content:", flush=True)
print(run("sed -n '1,120p' /opt/rocm-7.2.4/share/rocm/cmake/ROCMCheckTargetIds.cmake 2>/dev/null || find / -name 'ROCMCheckTargetIds.cmake' -path '*7.2.4*' 2>/dev/null | head -1"), flush=True)
print("DONE_READ_MODULE", flush=True)
