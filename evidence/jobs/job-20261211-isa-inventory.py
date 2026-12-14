import subprocess, os
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("BYPASS:", run("find /home/user/hipblaslt-bypass-gfx1201 -type f | head -60; echo ---; du -sh /home/user/hipblaslt-bypass-gfx1201"), flush=True)
print("CO_COUNT:", run("find /opt/rocm*/lib/hipblaslt -name '*.co' 2>/dev/null | wc -l; ls /opt/rocm/lib/hipblaslt/library/ 2>/dev/null | head -40; ls /opt/rocm-7.2.4/lib/hipblaslt/library/ 2>/dev/null | head -40"), flush=True)
print("CO_SAMPLE:", run("find /opt/rocm*/lib/hipblaslt -name '*gfx1201*.co' 2>/dev/null | head -20; echo ---; find /opt/rocm*/lib/hipblaslt -name '*.co' 2>/dev/null | head -20"), flush=True)
print("WINNERS_JSON_ON_BOX:", run("ls -la /home/user/hipblaslt-bypass-gfx1201/ 2>/dev/null; find /home/user/hipblaslt-bypass-gfx1201 -name '*.json' -o -name '*.yaml' -o -name '*.txt' 2>/dev/null | head -20"), flush=True)
print("DONE_ISA_INVENTORY", flush=True)
