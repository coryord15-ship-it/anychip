# ext-e4-probe3.py -- E4 probe round 3: FILTERED strings scan.
# Only prints AMDGPU wmma builtin tokens (amdgcn...) and v_wmma ISA
# mnemonics, plus any BuiltinsAMDGPU.def wmma lines. Small output.
import glob
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(*a):
    print(*a, flush=True)


SP = (r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
      r"\Lib\site-packages")
CORE = os.path.join(SP, "_rocm_sdk_core")
DEVEL = os.path.join(SP, "_rocm_sdk_devel")

log("== BuiltinsAMDGPU.def search + wmma lines:")
found_def = False
for base in (CORE, DEVEL):
    if not os.path.isdir(base):
        continue
    for p in glob.glob(os.path.join(base, "**", "BuiltinsAMDGPU.def"),
                       recursive=True):
        found_def = True
        log(f"   DEF: {p}")
        try:
            with open(p, "r", errors="replace") as f:
                for ln in f:
                    if "wmma" in ln and ("16x16x32" in ln or "16x16x64" in ln
                                         or "16x16x16" in ln):
                        log(f"      {ln.strip()[:220]}")
        except Exception as e:
            log(f"      read FAILED: {e}")
if not found_def:
    log("   (no BuiltinsAMDGPU.def shipped in the SDK)")

STR = re.compile(rb"[ -~]{6,}")
targets = []
for d in (os.path.join(CORE, "lib", "llvm", "bin"),
          os.path.join(CORE, "bin")):
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith((".exe", ".dll")):
                targets.append(os.path.join(d, fn))
builtin_toks = set()
isa_toks = set()
for p in targets:
    try:
        data = open(p, "rb").read()
    except Exception:
        continue
    for m in STR.finditer(data):
        s = m.group().decode("ascii", "replace")
        if "wmma" not in s:
            continue
        for tok in re.split(r"[^A-Za-z0-9_.]+", s):
            if "amdgcn" in tok and "wmma" in tok:
                builtin_toks.add(tok)
            elif tok.startswith("v_wmma"):
                isa_toks.add(tok)
log(f"== amdgcn wmma tokens ({len(builtin_toks)}):")
for h in sorted(builtin_toks):
    log(f"   {h}")
log(f"== v_wmma ISA mnemonics ({len(isa_toks)}):")
for h in sorted(isa_toks):
    log(f"   {h}")
log("PROBE3 DONE")
