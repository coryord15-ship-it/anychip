# ext-e4-probe2.py -- E4 probe round 2: dump every 'wmma' string compiled
# into the SDK clang/LLVM binaries, and glob the whole SDK for .def files.
# Read-only recon; compiles nothing.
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

log("== .def files anywhere under the SDK packages:")
for base in (CORE, DEVEL):
    if os.path.isdir(base):
        for p in glob.glob(os.path.join(base, "**", "*.def"), recursive=True):
            log(f"   {p}")

# printable-string scan of binaries in llvm/bin and SDK bin
STR = re.compile(rb"[ -~]{6,}")
targets = []
for d in (os.path.join(CORE, "lib", "llvm", "bin"),
          os.path.join(CORE, "bin")):
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith((".exe", ".dll")):
                targets.append(os.path.join(d, fn))
log(f"== scanning {len(targets)} binaries for 'wmma' / '16x16x32' strings:")
hits = set()
for p in targets:
    try:
        data = open(p, "rb").read()
    except Exception:
        continue
    for m in STR.finditer(data):
        s = m.group().decode("ascii", "replace")
        if "wmma" in s.lower():
            # keep tokens that look like builtin/intrinsic names
            for tok in re.split(r"[^A-Za-z0-9_.]+", s):
                if "wmma" in tok.lower() and len(tok) > 6:
                    hits.add(tok)
for h in sorted(hits):
    log(f"   {h}")
log(f"   (unique wmma tokens: {len(hits)})")
log("PROBE2 DONE")
