# rocblaslt-forensics3.py -- READ-ONLY, ultra-compact.
# Only lazy/master file names are ever listed; everything
# else is counts and totals. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
BACKENDS = os.path.join(USER, ".lmstudio", "extensions",
                        "backends")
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


def lazy_names(root):
    out = []
    if os.path.isdir(root):
        for dp, dn, fn in os.walk(root):
            for f in fn:
                if "lazy" in f.lower() and "tensile" in f.lower():
                    out.append(os.path.join(dp, f))
    return out


def count_tensile(root):
    n = 0
    if os.path.isdir(root):
        for dp, dn, fn in os.walk(root):
            n += sum(1 for f in fn
                     if f.lower().startswith("tensilelibrary"))
    return n


print("A. backends dir entries:", flush=True)
try:
    print("  ", sorted(os.listdir(BACKENDS)))
    vb_parent = os.path.dirname(VENDOR_BIN)
    print("   vendor pkg entries:", sorted(os.listdir(
        os.path.dirname(vb_parent))))
except OSError as e:
    print("   ERR", e)

print("B. VENDOR_BIN top-level:", flush=True)
try:
    names = []
    for e in sorted(os.scandir(VENDOR_BIN), key=lambda x: x.name):
        names.append(e.name + ("\\" if e.is_dir(
            follow_symlinks=False) else f"({sz(e.path)})"))
    print("  ", " | ".join(names))
except OSError as e:
    print("   ERR", e)
print("   TensileLibrary* under VENDOR_BIN:",
      count_tensile(VENDOR_BIN))
print("   lazy files under VENDOR_BIN:", lazy_names(VENDOR_BIN))

print("C. BACKEND (server exe dir):", flush=True)
backend = os.path.join(
    BACKENDS, "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
print("   TensileLibrary* count:", count_tensile(backend))
print("   lazy files:", lazy_names(backend))
try:
    names = [e.name + ("\\" if e.is_dir(follow_symlinks=False)
                       else f"({sz(e.path)})")
             for e in sorted(os.scandir(backend),
                             key=lambda x: x.name)]
    print("  ", " | ".join(names))
except OSError as e:
    print("   ERR", e)

print("D. env:", flush=True)
ps = ("foreach ($n in 'HIP_PATH','ROCM_PATH',"
      "'ROCBLAS_TENSILE_LIBPATH','HIPBLASLT_TENSILE_LIBPATH') {"
      " $m=[Environment]::GetEnvironmentVariable($n,'Machine');"
      " $u=[Environment]::GetEnvironmentVariable($n,'User');"
      " Write-Output ($n+' M=['+$m+'] U=['+$u+']') }")
r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                   capture_output=True, text=True, timeout=60)
print("  ", (r.stdout or "").replace("\n", " ;; ").strip())

print("E. Program Files ROCm exists:", os.path.isdir(PF_ROCM),
      os.listdir(PF_ROCM) if os.path.isdir(PF_ROCM) else "",
      flush=True)

print("F. SDK_BIN dlls (blas/hip):", flush=True)
try:
    for f in sorted(os.listdir(SDK_BIN)):
        if f.lower().endswith(".dll") and (
                "blas" in f.lower() or "hip64" in f.lower()):
            print(f"   {f} ({sz(os.path.join(SDK_BIN, f))} B)")
    print("   subdirs:",
          [d for d in sorted(os.listdir(SDK_BIN))
           if os.path.isdir(os.path.join(SDK_BIN, d))])
except OSError as e:
    print("   ERR", e)

print("G. exact lazy checks:", flush=True)
for p in (
    os.path.join(SDK_BIN, "hipblaslt", "library", LAZY),
    os.path.join(SDK_BIN, "hipblaslt", "library", LAZY + ".zlib"),
    os.path.join(SDK_BIN, "hipblaslt", "library", "gfx1201",
                 LAZY),
    os.path.join(SDK_BIN, "hipblaslt", "library", "gfx1201",
                 LAZY + ".zlib"),
    os.path.join(SDK_BIN, "rocblas", "library", LAZY),
):
    print(f"   {'EXISTS' if os.path.isfile(p) else 'absent'}"
          f" ({sz(p)} B)  {p}")

print("H. hipblaslt/library top level:", flush=True)
hl = os.path.join(SDK_BIN, "hipblaslt", "library")
if os.path.isdir(hl):
    files = [f for f in os.listdir(hl)
             if os.path.isfile(os.path.join(hl, f))]
    dirs = [f for f in os.listdir(hl)
            if os.path.isdir(os.path.join(hl, f))]
    print(f"   {len(files)} files, subdirs: {dirs}")
    print("   lazy names at top:",
          [f for f in files if "lazy" in f.lower()])

print("I. site-packages rocm pkgs:", flush=True)
try:
    print("  ", [d for d in sorted(os.listdir(VENV_SP))
                 if "rocm" in d.lower()])
except OSError as e:
    print("   ERR", e)

print("FORENSICS3 DONE", flush=True)
