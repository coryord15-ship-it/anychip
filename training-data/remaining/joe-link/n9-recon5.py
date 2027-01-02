# n9-recon5.py -- print ggml-vulkan CMakeLists lines 1-40 verbatim.
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
p = (r"D:\YourProject\moe-arm2\pr32395-build\src\ggml\src"
     r"\ggml-vulkan\CMakeLists.txt")
with open(p, errors="replace") as f:
    lines = f.readlines()
for i, line in enumerate(lines[:40], 1):
    print(f"{i}: {line.rstrip()}", flush=True)
print("\nN9-RECON5 DONE", flush=True)
