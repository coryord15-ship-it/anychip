import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
SP = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"
print("=== AssemblerPath assignments:", flush=True)
print(run(f"grep -n 'AssemblerPath' {SP}/Common.py | head -8")[:700], flush=True)
ln = run(f"grep -n 'def tryAssembler' {SP}/Common.py | head -1 | cut -d: -f1")
print("tryAssembler at line: " + ln, flush=True)
if ln.isdigit():
    print(run(f"sed -n '{ln},{int(ln)+30}p' {SP}/Common.py")[:1900], flush=True)
print("=== SupportedISA derivation:", flush=True)
print(run(f"grep -n '\"SupportedISA\"' {SP}/Common.py | head -6")[:500], flush=True)
print("DONE_TRYASM", flush=True)
