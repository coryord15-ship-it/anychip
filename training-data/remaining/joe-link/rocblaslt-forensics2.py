# rocblaslt-forensics2.py -- READ-ONLY, narrow questions,
# compact output. Follows forensics v1 (whose tail showed
# the venv hipblaslt library has a per-arch gfx1201 subdir
# with 146 payload files). ASCII only.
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
VENV_SP = (r"D:\YourProject\gpu-driver-research\windows"
           r"\venv-rocm10\Lib\site-packages")
SDK_BIN = os.path.join(VENV_SP, "_rocm_sdk_libraries", "bin")
PF_ROCM = r"C:\Program Files\AMD\ROCm"
LAZY = "TensileLibrary_lazy_gfx1201.dat"


def sz(p):
    try:
        return f"{os.path.getsize(p):,}"
    except OSError:
        return "?"


def check(path):
    print(f"  {'EXISTS' if os.path.isfile(path) else 'absent'}"
          f"  {path}  ({sz(path)} B)" if os.path.isfile(path)
          else f"  absent   {path}")


def dir_total(path):
    n, total = 0, 0
    for dp, dn, fn in os.walk(path):
        for f in fn:
            n += 1
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return n, total


print("== 1. VENDOR_BIN top level ==", flush=True)
try:
    for e in sorted(os.scandir(VENDOR_BIN), key=lambda x: x.name):
        if e.is_dir(follow_symlinks=False):
            print(f"  DIR   {e.name}\\")
        else:
            print(f"  FILE  {e.name}  ({sz(e.path)} B)")
except OSError as e:
    print("  ERR", e)

print("== 2. lazy dat anywhere under VENDOR_BIN / BACKEND ==",
      flush=True)
for root in (VENDOR_BIN, BACKEND):
    found = []
    for dp, dn, fn in os.walk(root):
        for f in fn:
            if f.lower().startswith("tensilelibrary"):
                found.append(os.path.join(dp, f))
    print(f"  under {root}: {len(found)} TensileLibrary* files")
    for p in found[:20]:
        print(f"    {p}  ({sz(p)} B)")

print("== 3. env vars ==", flush=True)
ps = ("foreach ($n in 'HIP_PATH','ROCM_PATH',"
      "'ROCBLAS_TENSILE_LIBPATH','HIPBLASLT_TENSILE_LIBPATH') {"
      " $m=[Environment]::GetEnvironmentVariable($n,'Machine');"
      " $u=[Environment]::GetEnvironmentVariable($n,'User');"
      " Write-Output ($n+' M=['+$m+'] U=['+$u+']') }")
r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                   capture_output=True, text=True, timeout=60)
print(" ", (r.stdout or "").replace("\n", "\n  ").strip())

print("== 4. Program Files ROCm ==", flush=True)
print("  exists:", os.path.isdir(PF_ROCM),
      os.listdir(PF_ROCM) if os.path.isdir(PF_ROCM) else "")

print("== 5. venv _rocm_sdk_libraries ==", flush=True)
print("  SDK_BIN exists:", os.path.isdir(SDK_BIN))
try:
    dlls = [f for f in sorted(os.listdir(SDK_BIN))
            if f.lower().endswith(".dll")
            and ("blas" in f.lower() or "hip64" in f.lower())]
    for d in dlls:
        print(f"  DLL {d}  ({sz(os.path.join(SDK_BIN, d))} B)")
    subs = [d for d in sorted(os.listdir(SDK_BIN))
            if os.path.isdir(os.path.join(SDK_BIN, d))]
    print("  subdirs:", subs)
except OSError as e:
    print("  ERR", e)

print("== 6. the exact lazy file, candidate locations ==",
      flush=True)
check(os.path.join(SDK_BIN, "hipblaslt", "library", LAZY))
check(os.path.join(SDK_BIN, "hipblaslt", "library",
                   "gfx1201", LAZY))
check(os.path.join(SDK_BIN, "rocblas", "library", LAZY))
check(os.path.join(VENDOR_BIN, "hipblaslt", "library", LAZY))
check(os.path.join(VENDOR_BIN, "rocblas", "library", LAZY))

print("== 7. hipblaslt/library listings (TensileLibrary* + .dat) ==",
      flush=True)
for d in (os.path.join(SDK_BIN, "hipblaslt", "library"),
          os.path.join(SDK_BIN, "hipblaslt", "library",
                       "gfx1201")):
    print(f"  DIR {d}  exists={os.path.isdir(d)}")
    if os.path.isdir(d):
        names = [f for f in sorted(os.listdir(d))
                 if os.path.isfile(os.path.join(d, f))
                 and ("tensilelibrary" in f.lower()
                      or f.lower().endswith(".dat"))]
        for f in names:
            print(f"    {f}  ({sz(os.path.join(d, f))} B)")
        subs = [x for x in sorted(os.listdir(d))
                if os.path.isdir(os.path.join(d, x))]
        print("    subdirs:", subs)
        n, total = dir_total(d)
        print(f"    total: {n} files, {total:,} B")

print("== 8. rocblas/library totals ==", flush=True)
for d in (os.path.join(SDK_BIN, "rocblas", "library"),):
    if os.path.isdir(d):
        n, total = dir_total(d)
        print(f"  {d}: {n} files, {total:,} B")
        check(os.path.join(d, "TensileLibrary.dat"))
        check(os.path.join(d, LAZY))

print("FORENSICS2 DONE", flush=True)
