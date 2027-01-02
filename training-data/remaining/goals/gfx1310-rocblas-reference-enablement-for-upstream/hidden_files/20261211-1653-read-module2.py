import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("cat /opt/rocm-7.2.4/share/rocmcmakebuildtools/cmake/ROCMCheckTargetIds.cmake"), flush=True)
print("DONE_READ_MODULE2", flush=True)
