import subprocess, time
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("HB start inventory", flush=True)
print(run("ls -la ~/ | grep -iE 'readiness|checker|hipblas|bypass'"), flush=True)
print(run("find ~ -maxdepth 2 \\( -iname '*readiness*' -o -iname '*checker*' \\) 2>/dev/null | head -40"), flush=True)
print(run("ls -laR ~/amd-readiness-checker 2>/dev/null | head -80"), flush=True)
print(run("find ~/hipblaslt-bypass-gfx1201 -type f -exec ls -l {} \\; ; ls -la ~/hipblaslt-bypass-gfx1201.tar.gz; sha256sum ~/hipblaslt-bypass-gfx1201.tar.gz"), flush=True)
print("HB bypass files listed", flush=True)
print(run("cat ~/hipblaslt-bypass-gfx1201/README.md"), flush=True)
print(run("cat ~/hipblaslt-bypass-gfx1201/install.sh; echo ---UNINSTALL---; cat ~/hipblaslt-bypass-gfx1201/uninstall.sh"), flush=True)
print(run("ps -p 90764 -o pid,etime,cmd 2>/dev/null; rocm-smi --showmeminfo vram 2>/dev/null | head -12"), flush=True)
print("DONE_INVENTORY1", flush=True)
