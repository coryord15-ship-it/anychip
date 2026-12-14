import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("find /home/user/hipblaslt-bypass-gfx1201 -type f | head -40 && echo --- && du -sh /home/user/hipblaslt-bypass-gfx1201")[:1800], flush=True)
print(run("for f in /home/user/hipblaslt-bypass-gfx1201/*.md /home/user/hipblaslt-bypass-gfx1201/README*; do [ -f \"$f\" ] && echo \"== $f\" && head -30 \"$f\"; done")[:2200], flush=True)
print("DONE_BYPASS_INVENTORY", flush=True)
