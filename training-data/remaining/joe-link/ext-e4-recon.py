# ext-e4-recon.py -- E4 (Bob #30 WMMA peak): locate the ROCm/HIP toolchain
# on Cory's PC (scoped roots only) and dump the exact gfx12 WMMA builtin
# spellings from clang's BuiltinsAMDGPU.def. Read-only; compiles nothing.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(*a):
    print(*a, flush=True)


ROOTS = [
    r"C:\Program Files\AMD",
    r"C:\Program Files (x86)\AMD",
    r"D:\YourProject",
    r"~\.lmstudio",
    r"~\AppData\Local\Programs\LMS",
    r"~\AppData\Local\LM Studio",
]

# shallow-ish walk with depth cap, hunting specific filenames
WANT = ("hipcc.exe", "hipcc.bat", "clang.exe", "amdclang.exe",
        "builtinsamdgpu.def")
MAXDEPTH = 7

found = {w: [] for w in WANT}
hip_dirs = []

for root in ROOTS:
    if not os.path.isdir(root):
        log(f"ROOT MISSING: {root}")
        continue
    log(f"ROOT: {root}")
    base_depth = root.rstrip("\\").count("\\")
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath.rstrip("\\").count("\\") - base_depth
        if depth > MAXDEPTH:
            dirnames[:] = []
            continue
        # skip huge irrelevant trees
        low = dirpath.lower()
        if any(s in low for s in (r"\models", r"\node_modules", r"\venv",
                                 r"\site-packages", r"\models")):
            dirnames[:] = []
            continue
        for fn in filenames:
            lf = fn.lower()
            if lf in found:
                p = os.path.join(dirpath, fn)
                found[lf].append(p)
                if lf in ("hipcc.exe", "hipcc.bat"):
                    hip_dirs.append(dirpath)

for w in WANT:
    hits = found[w]
    log(f"== {w}: {len(hits)} hit(s)")
    for h in hits[:12]:
        log(f"   {h}")

# version + def grep for each hipcc found
import glob
for hd in sorted(set(hip_dirs)):
    log(f"--- toolchain dir: {hd}")
    for exe in ("hipcc.exe", "clang.exe", "amdclang.exe"):
        p = os.path.join(hd, exe)
        if os.path.exists(p):
            try:
                r = subprocess.run([p, "--version"], capture_output=True,
                                   text=True, timeout=60)
                first = (r.stdout or r.stderr).strip().splitlines()
                log(f"    {exe} --version: {first[0] if first else '(no output)'}")
            except Exception as e:
                log(f"    {exe} --version FAILED: {e}")
    # look for BuiltinsAMDGPU.def near this toolchain (include tree)
    cands = []
    up = hd
    for _ in range(3):
        up = os.path.dirname(up)
        cands += glob.glob(os.path.join(
            up, "**", "BuiltinsAMDGPU.def"), recursive=True)
    cands = sorted(set(cands))
    for c in cands[:3]:
        log(f"    DEF: {c}")
        try:
            with open(c, "r", errors="replace") as f:
                lines = f.readlines()
            hits = [ln.rstrip() for ln in lines
                    if "wmma" in ln.lower() and
                    ("16x16x32" in ln or "iu4" in ln.lower() or
                     "iu8" in ln.lower() or "fp8" in ln.lower())]
            log(f"    wmma 16x16x32/iu/fp8 lines: {len(hits)}")
            for h in hits[:60]:
                log(f"      {h.strip()}")
        except Exception as e:
            log(f"    def read FAILED: {e}")

log("RECON DONE")
