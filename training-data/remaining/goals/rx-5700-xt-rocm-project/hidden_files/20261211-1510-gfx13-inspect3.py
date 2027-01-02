import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
llc = "/opt/rocm-7.2.4/llvm/bin/llc"
tg = run(f"'{llc}' -march=amdgcn -mcpu=help 2>&1 | grep -aoE 'gfx[0-9]+[a-z0-9]*' | sort -u")
lines = [l for l in tg.split("\n") if l]
print("AMDGPU_TARGETS_COUNT: " + str(len(lines)), flush=True)
print("NEWEST_TARGETS: " + ", ".join(lines[-10:]), flush=True)
print("GFX13_PRESENT: " + ("YES" if any(l.startswith("gfx13") for l in lines) else "NO"), flush=True)
print("DONE_GFX13_INSPECT3", flush=True)
