# n9-recon6.py -- inspect shader include usage in vulkan-shaders.
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = (r"D:\YourProject\moe-arm2\pr32395-build\src\ggml\src"
     r"\ggml-vulkan\vulkan-shaders")
p = os.path.join(D, "copy_from_quant.comp")
with open(p, errors="replace") as f:
    lines = f.readlines()
print("=== copy_from_quant.comp head ===", flush=True)
for i, ln in enumerate(lines[:12], 1):
    print(f"{i}: {ln.rstrip()}", flush=True)

inc_re = re.compile(r'#include\s*[<"]([^>"]+)[>"]')
ext_re = re.compile(r'GOOGLE_include|pragma once')
users = {}
ext_files = []
for name in sorted(os.listdir(D)):
    fp = os.path.join(D, name)
    if not os.path.isfile(fp):
        continue
    with open(fp, errors="replace") as f:
        txt = f.read()
    for m in inc_re.finditer(txt):
        users.setdefault(m.group(1), []).append(name)
    if ext_re.search(txt):
        ext_files.append(name)
print("\n=== include targets ===", flush=True)
for k, v in sorted(users.items()):
    print(f"  {k}: used by {len(v)} files, exists:",
          os.path.isfile(os.path.join(D, k)), flush=True)
print("\nfiles mentioning GOOGLE_include/pragma once:",
      ext_files, flush=True)
print("\nN9-RECON6 DONE", flush=True)
