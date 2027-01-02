#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
T="~/src/rocm-libraries/projects/hiptensor"
hb("tree files using hiptensorCreateContraction")
rc,o=run(f"grep -rl 'hiptensorCreateContraction' {T}/test {T}/samples {T}/library 2>/dev/null | head -10")
out(o[-1200:])
hb("usage excerpt: modes/strides/alignment in the first matching test")
rc,o=run(f"f=$(grep -rl 'hiptensorCreateContraction' {T}/test {T}/samples 2>/dev/null | head -1); echo FILE=$f; grep -n 'modeA\\|modesA\\|extent\\|stride\\|alignment\\|CreateTensorDescriptor' $f | head -30")
out(o[-3000:])
hb("ARCH_MISMATCH emission sites in library source")
rc,o=run(f"grep -rn 'ARCH_MISMATCH' {T}/library/src 2>/dev/null | head -15")
out(o[-2500:])
out("[done] htbuild-treeusage")
