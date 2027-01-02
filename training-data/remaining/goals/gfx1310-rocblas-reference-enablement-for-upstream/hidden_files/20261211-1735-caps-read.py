import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
SP = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"
print("=== AsmCaps.py defs:", flush=True)
print(run(f"grep -n '^def \\|^class \\|^AsmCaps\\|def initAsmCaps\\|return.*[Cc]aps' {SP}/AsmCaps.py | head -15")[:700], flush=True)
print("=== TensileCreateLibrary AsmCaps usage:", flush=True)
print(run(f"grep -n 'AsmCaps\\|supportedArchs' {SP}/TensileCreateLibrary.py | head -15")[:900], flush=True)
print("=== the check block:", flush=True)
print(run(f"grep -n 'No requested architecture' {SP}/TensileCreateLibrary.py")[:200], flush=True)
ln = run(f"grep -n 'No requested architecture' {SP}/TensileCreateLibrary.py | head -1 | cut -d: -f1")
if ln.isdigit():
    a = max(1, int(ln)-22)
    print(run(f"sed -n '{a},{int(ln)+4}p' {SP}/TensileCreateLibrary.py")[:1600], flush=True)
print("DONE_CAPS_READ", flush=True)
