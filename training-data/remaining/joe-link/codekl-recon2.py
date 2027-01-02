# codekl-recon2.py -- E3: inventory code files
# across ALL of D:\YourProject, totals per
# top-level subdir, same exclusions as recon1
# (venv/.git/caches out). Read-only. ASCII only.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject"
EXTS = {".py", ".cpp", ".h", ".hpp", ".c", ".cc",
        ".cxx", ".hxx", ".cu", ".cuh"}
SKIP_PARTS = {"venv", "venv-rocm10", "site-packages",
              ".git", "__pycache__", "node_modules",
              ".venv", "env"}
MAXFILE = 150000

print("top-level entries:", flush=True)
for name in sorted(os.listdir(ROOT)):
    p = os.path.join(ROOT, name)
    print(f"  {'DIR ' if os.path.isdir(p) else 'FILE'}"
          f" {name}", flush=True)

print("\nper-subdir code totals (files <= "
      f"{MAXFILE} B):", flush=True)
grand_n, grand_b = 0, 0
for name in sorted(os.listdir(ROOT)):
    top = os.path.join(ROOT, name)
    if not os.path.isdir(top):
        continue
    n, b = 0, 0
    byext = {}
    for dirpath, dirnames, filenames in os.walk(top):
        dirnames[:] = [d for d in dirnames
                       if d not in SKIP_PARTS]
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in EXTS:
                continue
            fp = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                continue
            if sz <= MAXFILE:
                n += 1
                b += sz
                byext[ext] = byext.get(ext, 0) + 1
    grand_n += n
    grand_b += b
    print(f"  {name}: {n} files, {b} bytes {byext}",
          flush=True)
print(f"GRAND TOTAL: {grand_n} files, {grand_b} bytes",
      flush=True)
print("CODEKL-RECON2 DONE", flush=True)
