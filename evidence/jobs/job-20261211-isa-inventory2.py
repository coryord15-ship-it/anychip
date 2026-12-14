import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("BYPASS_FILES:", run("find /home/user/hipblaslt-bypass-gfx1201 -type f -exec ls -lh {} \\;"), flush=True)
print("HH_CO:", run("ls -lh /opt/rocm-7.2.4/lib/hipblaslt/library/*HH*HH*gfx1201.co /opt/rocm-7.2.4/lib/hipblaslt/library/*HH_SH*gfx1201.co 2>/dev/null; ls /opt/rocm-7.2.4/lib/hipblaslt/library/ | grep -i gfx1201 | wc -l"), flush=True)
print("DONE2", flush=True)
