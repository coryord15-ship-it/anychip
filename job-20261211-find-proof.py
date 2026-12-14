import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("find /home/user -name '*proof1201*' 2>/dev/null | head -20")[:1200], flush=True)
print(run("ls /home/user/hipblaslt-bypass-gfx1201/; echo ---; find /home/user -maxdepth 3 -name 'hipblaslt-bench' 2>/dev/null; ls /opt/rocm-7.2.4/bin/ | grep -i blas")[:1200], flush=True)
print("DONE_FIND_PROOF", flush=True)
