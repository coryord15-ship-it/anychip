# n9-recon2.py -- hunt for Vulkan dev pieces in scoped roots only.
# ASCII only. Read-only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def find(root, names, maxdepth=6):
    hits = []
    if not os.path.isdir(root):
        print(f"  (missing root) {root}", flush=True)
        return hits
    root_depth = root.rstrip("\\").count("\\")
    for cur, dirs, files in os.walk(root):
        if cur.count("\\") - root_depth > maxdepth:
            dirs[:] = []
            continue
        for f in files:
            if f.lower() in names:
                hits.append(os.path.join(cur, f))
    return hits


print("=== Windows Kits: vulkan-1.lib / vulkan headers ===", flush=True)
for h in find(r"C:\Program Files (x86)\Windows Kits",
              {"vulkan-1.lib", "vulkan_core.h"}):
    print("  ", h, flush=True)

print("=== scoped roots: glslc / glslangValidator / vulkan-1.lib ===",
      flush=True)
for root in (r"C:\Program Files", r"C:\Program Files (x86)",
             r"D:\YourProject", r"~"):
    hs = find(root, {"glslc.exe", "glslangvalidator.exe",
                     "vulkan-1.lib"}, maxdepth=5)
    for h in hs:
        print("  ", h, flush=True)
    print(f"  done {root}: {len(hs)} hits", flush=True)

print("=== D: free space / git version ===", flush=True)
r = subprocess.run(["git", "--version"], capture_output=True,
                   text=True, timeout=30)
print((r.stdout or "").strip(), flush=True)

print("\nN9-RECON2 DONE", flush=True)
