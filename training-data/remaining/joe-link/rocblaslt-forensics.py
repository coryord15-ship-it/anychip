# rocblaslt-forensics.py -- READ-ONLY inventory for the
# rocBLASLt TensileLibrary_lazy_gfx1201.dat fallback hunt.
# Finds every TensileLibrary* file in the plausible roots:
# LM Studio vendor bin, LM Studio backend dir, HIP SDK
# installs under Program Files\AMD\ROCm, and the
# venv-rocm10 torch tree (torch works: 138 TF FP16).
# No writes, no loads, no GPU. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
BACKEND = os.path.join(
    USER, ".lmstudio", "extensions", "backends",
    "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
VENV = r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
PF_ROCM = r"C:\Program Files\AMD\ROCm"


def fmt(n):
    return f"{n:,}"


def list_dir(path, depth=0, max_depth=2):
    """Print a shallow tree with file sizes."""
    pad = "  " * depth
    try:
        entries = sorted(os.scandir(path), key=lambda e: e.name)
    except OSError as e:
        print(f"{pad}[cannot read {path}: {e}]")
        return
    for e in entries:
        try:
            if e.is_dir(follow_symlinks=False):
                print(f"{pad}{e.name}\\")
                if depth < max_depth:
                    list_dir(e.path, depth + 1, max_depth)
            else:
                print(f"{pad}{e.name}  ({fmt(e.stat().st_size)} B)")
        except OSError:
            pass


def tensile_walk(root, label):
    """Walk root; report every TensileLibrary* file and a
    per-directory count of kernel payload files."""
    print(f"--- Tensile walk: {label} :: {root}")
    if not os.path.isdir(root):
        print("    (root does not exist)")
        return
    hits = []
    dir_counts = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for fn in filenames:
            low = fn.lower()
            if "tensilelibrary" in low:
                p = os.path.join(dirpath, fn)
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    sz = -1
                hits.append((p, sz))
            if low.endswith((".hsaco", ".co")) or (
                    "gfx120" in low and low.endswith(".dat")):
                dir_counts[dirpath] = dir_counts.get(dirpath, 0) + 1
    if hits:
        for p, sz in hits:
            print(f"    {p}  ({fmt(sz)} B)")
    else:
        print("    (no TensileLibrary* files)")
    for d, c in sorted(dir_counts.items()):
        print(f"    [payload files x{c}] {d}")


def env_dump():
    print("--- environment (Machine / User / process) ---")
    ps = (
        "$names = 'HIP_PATH','ROCM_PATH','ROCBLAS_TENSILE_LIBPATH',"
        "'HIPBLASLT_TENSILE_LIBPATH','HIPBLASLT_TENSILE_LIBPATH',"
        "'PATH';"
        "foreach ($n in $names) {"
        "  $m = [Environment]::GetEnvironmentVariable($n,'Machine');"
        "  $u = [Environment]::GetEnvironmentVariable($n,'User');"
        "  Write-Output ($n + ' [Machine]=' + $m);"
        "  Write-Output ($n + ' [User]=' + $u);"
        "}"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, text=True, timeout=60)
    for line in (r.stdout or "").splitlines():
        if "PATH [Machine]=" in line or "PATH [User]=" in line:
            print("   ", line[:400])
        else:
            print("   ", line)
    print("    process HIP_PATH:", os.environ.get("HIP_PATH"))
    print("    process ROCM_PATH:", os.environ.get("ROCM_PATH"))


print("=== VENDOR BIN full tree (depth 3) ===", flush=True)
print(VENDOR_BIN)
list_dir(VENDOR_BIN, 0, 3)

print()
print("=== BACKEND dir (depth 1) ===", flush=True)
print(BACKEND)
list_dir(BACKEND, 0, 1)

print()
env_dump()

print()
print("=== Program Files AMD ROCm ===", flush=True)
if os.path.isdir(PF_ROCM):
    for name in sorted(os.listdir(PF_ROCM)):
        print("  version dir:", name)
    tensile_walk(PF_ROCM, "HIP SDK")
else:
    print("  (no C:\\Program Files\\AMD\\ROCm)")

print()
tensile_walk(VENDOR_BIN, "vendor bin")
tensile_walk(BACKEND, "backend dir")

print()
print("=== venv-rocm10 ===", flush=True)
print("venv exists:", os.path.isdir(VENV))
if os.path.isdir(VENV):
    sp = os.path.join(VENV, "Lib", "site-packages")
    print("site-packages exists:", os.path.isdir(sp))
    if os.path.isdir(sp):
        pkgs = [d for d in sorted(os.listdir(sp))
                if "rocm" in d.lower() or d.lower().startswith("torch")]
        print("rocm/torch packages:", pkgs)
    tensile_walk(VENV, "venv-rocm10")
    # torch version + where its dlls live
    tl = os.path.join(sp, "torch", "lib")
    if os.path.isdir(tl):
        dlls = [f for f in sorted(os.listdir(tl))
                if f.lower().endswith(".dll")
                and ("blas" in f.lower() or "hip" in f.lower())]
        print("torch/lib BLAS/HIP dlls:", dlls)

print()
print("FORENSICS DONE", flush=True)
