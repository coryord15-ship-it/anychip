# ext-e4-recon2.py -- E4 recon round 2: targeted listings (no broad walk).
# Round 1 pruned every path containing "\venv", which killed the ROCm
# torch venv -- a prime candidate. This round lists candidate dirs
# directly and asks Windows where the toolchain lives.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(*a):
    print(*a, flush=True)


def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"FAILED: {e}"


log("== where hipcc / clang / amdclang:")
log(run(["where", "hipcc"]).strip() or "(none)")
log(run(["where", "clang"]).strip() or "(none)")
log(run(["where", "amdclang"]).strip() or "(none)")
log("== env:")
for k in ("ROCM_PATH", "HIP_PATH", "HIP_PATH_64"):
    log(f"   {k} = {os.environ.get(k, '(unset)')}")

CANDS = [
    r"C:\Program Files\AMD\ROCm",
    r"D:\YourProject\gpu-driver-research\windows",
    r"D:\YourProject\gpu-driver-research",
    r"D:\YourProject\moe-arm2\lemonade-b1391",
]
for c in CANDS:
    log(f"== list {c}:")
    if os.path.isdir(c):
        try:
            for e in sorted(os.listdir(c)):
                log(f"   {e}")
        except Exception as e:
            log(f"   FAILED: {e}")
    else:
        log("   (missing)")

VENV_SP = (r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
           r"\Lib\site-packages")
log(f"== rocm dirs in {VENV_SP}:")
if os.path.isdir(VENV_SP):
    for e in sorted(os.listdir(VENV_SP)):
        if "rocm" in e.lower() or "hip" in e.lower() or "amd" in e.lower():
            log(f"   {e}")

# targeted hunt inside any _rocm_sdk* trees: bin/clang.exe, hipcc, def file
import glob
for pat in (os.path.join(VENV_SP, "_rocm_sdk*", "**", "hipcc*"),
            os.path.join(VENV_SP, "_rocm_sdk*", "**", "clang.exe"),
            os.path.join(VENV_SP, "_rocm_sdk*", "**", "amdclang.exe"),
            os.path.join(VENV_SP, "_rocm_sdk*", "**", "BuiltinsAMDGPU.def"),
            os.path.join(VENV_SP, "torch", "**", "BuiltinsAMDGPU.def")):
    hits = glob.glob(pat, recursive=True)
    log(f"== glob {os.path.basename(pat)} under _rocm_sdk*/torch: {len(hits)}")
    for h in hits[:8]:
        log(f"   {h}")

log("RECON2 DONE")
