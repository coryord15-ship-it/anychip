import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
SP = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"
print("=== getCapabilitiesCache head (26-80):", flush=True)
print(run(f"sed -n '26,80p' {SP}/AsmCaps.py")[:1900], flush=True)
print("=== Common.py AsmCaps assignment:", flush=True)
print(run(f"grep -n 'AsmCaps' {SP}/Common.py | head -12")[:800], flush=True)
VENV = "~/src/rocblas-gfx1310-build/virtualenv/bin/python3"
code = ("from Tensile.AsmCaps import getCapabilitiesCache\n"
        "from collections import namedtuple\n"
        "V = namedtuple('V', ['major','minor','patch'])\n"
        "for v in [V(7,2,0), V(7,2,53211), V(6,4,0)]:\n"
        "    try:\n"
        "        c = getCapabilitiesCache(v)\n"
        "        print(v, 'entries:', len(c), 'gfx1201:', c.get((12,0,1),{}).get('SupportedISA'), 'gfx1310:', c.get((13,1,0),{}).get('SupportedISA'))\n"
        "    except Exception as e:\n"
        "        print(v, 'EXC:', type(e).__name__, str(e)[:120])\n")
print("=== cache probe:\n" + run(f"{VENV} -c \"{code}\"", timeout=120)[-700:], flush=True)
print("DONE_CACHE_PROBE", flush=True)
