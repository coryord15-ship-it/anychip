import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
SP = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"
print("=== warning source:", flush=True)
print(run(f"grep -rn 'not supported by ROCm' {SP} --include='*.py' | head -5")[:600], flush=True)
loc = run(f"grep -rln 'not supported by ROCm' {SP} --include='*.py' | head -1")
ln = run(f"grep -n 'not supported by ROCm' {loc} | head -1 | cut -d: -f1") if loc else ""
print("FILE: " + loc + " LINE: " + ln, flush=True)
if ln.isdigit():
    a = max(1, int(ln)-30)
    print(run(f"sed -n '{a},{int(ln)+6}p' {loc}")[:2100], flush=True)
print("DONE_WARN_SRC", flush=True)
