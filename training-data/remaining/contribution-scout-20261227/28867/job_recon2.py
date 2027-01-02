import os, subprocess

def run(cmd, timeout=60, cwd=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as e:
        return f"ERR {e}"

def tree(path, depth=2, prefix=""):
    out = []
    if not os.path.exists(path):
        return [f"MISSING {path}"]
    try:
        names = sorted(os.listdir(path))
    except Exception as e:
        return [f"ERR {path} {e}"]
    for name in names:
        p = os.path.join(path, name)
        if os.path.isdir(p):
            out.append(f"{prefix}DIR  {name}")
            if depth > 1:
                out += tree(p, depth - 1, prefix + "  ")
        else:
            out.append(f"{prefix}FILE {name}")
    return out

print("=== sdk-assembled ===")
print("\n".join(tree(r"D:\tools\sdk-assembled", depth=2)[:80]))

print("=== strata venv site-packages ===")
sp = r"D:\strata-test-20261220\.rocm-win\Lib\site-packages"
print("\n".join(tree(sp, depth=1)[:60]))

print("=== find hip_runtime.h + hip cmake (bounded) ===")
for root in (sp, r"D:\tools\sdk-assembled"):
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        if rel.count(os.sep) > 6:
            dirnames[:] = []
            continue
        if "hip_runtime.h" in filenames:
            print("HIPHDR", os.path.join(dirpath, "hip_runtime.h"))
        if "hip-config.cmake" in filenames or "hip-config-version.cmake" in filenames:
            print("HIPCMAKE", dirpath)
        if "rocblas" in dirnames and "lib" in rel.lower():
            pass

print("=== hipconfig from strata venv ===")
scripts = r"D:\strata-test-20261220\.rocm-win\Scripts"
print("path:", run([os.path.join(scripts, "hipconfig.exe"), "--path"], timeout=30))
print("version:", run([os.path.join(scripts, "hipconfig.exe"), "--version"], timeout=30))
print("rocmpath:", run([os.path.join(scripts, "hipconfig.exe"), "--rocmpath"], timeout=30))

print("=== hipInfo (first 40 lines) ===")
hi = run([os.path.join(scripts, "hipInfo.exe")], timeout=60)
print("\n".join(hi.split("\n")[:40]))

print("=== bisect30039 top ===")
print("\n".join(tree(r"D:\tools\bisect30039", depth=1)[:30]))
print("RECON2 DONE")
