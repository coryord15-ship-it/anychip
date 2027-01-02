import subprocess
def run(cmd, timeout=400):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
patch = r'''
import re
DIRS = ["~/src/rocm-libraries-1310/shared/tensile/Tensile",
        "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"]
for d in DIRS:
    # 1) Common.py SupportedISA
    p = d + "/Common.py"
    s = open(p).read()
    if "(13,1,0)" not in s and "(13, 1, 0)" not in s:
        s2 = s.replace("(12,5,0), (12,5,1)]", "(12,5,0), (12,5,1), (13,1,0)]", 1)
        print(p, "SupportedISA patched" if s2 != s else "PATTERN MISS")
        s = s2
    else:
        print(p, "already has 1310")
    open(p, "w").write(s)
    # 2) AsmCaps.py main table entry clone
    p = d + "/AsmCaps.py"
    s = open(p).read()
    if "(13, 1, 0)" in s:
        print(p, "already has (13, 1, 0)")
        continue
    start = s.find("(12, 0, 1): {")
    if start < 0:
        print(p, "ENTRY NOT FOUND"); continue
    nxt = s.find("\n     (", start + 10)
    if nxt < 0:
        print(p, "NEXT KEY NOT FOUND"); continue
    block = s[start:nxt]
    clone = block.replace("(12, 0, 1): {", "(13, 1, 0): {", 1)
    s = s[:nxt] + "\n     " + clone.rstrip() + s[nxt:]
    open(p, "w").write(s)
    print(p, "AsmCaps entry cloned, block chars:", len(block))
'''
rc, out = run("python3 << 'PYEOF'\n" + patch + "\nPYEOF", timeout=120)
print("REGPATCH:\n" + out[-700:], flush=True)
VENV = "~/src/rocblas-gfx1310-build/virtualenv/bin/python3"
TC = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile/bin/TensileCreateLibrary"
LOGIC = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
ENV = "export PATH=~/rocm-staging-root/bin:$PATH; export ROCM_VERSION=7.2.53211; "
rc, out = run(f"{ENV} timeout 280 {VENV} {TC} --architecture=gfx1310 --verbose=1 --code-object-version=V5 --cxx-compiler=~/rocm-staging-root/bin/amdclang++ --library-format=msgpack --no-enumerate {LOGIC} /tmp/tensile-probe-gfx1310-b HIP 2>&1 | head -30", timeout=320)
print(f"PROBE_1310_AFTER_PATCH rc={rc}:\n" + out[:1300], flush=True)
print("DONE_TENSILE_REGPATCH", flush=True)
