# n9-recon7.py -- print vulkan-shaders-gen.cpp lines 330-440 (the
# compile + failure-test logic).
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
p = (r"D:\YourProject\moe-arm2\pr32395-build\src\ggml\src"
     r"\ggml-vulkan\vulkan-shaders\vulkan-shaders-gen.cpp")
with open(p, errors="replace") as f:
    lines = f.readlines()
for i in range(329, min(440, len(lines))):
    print(f"{i + 1}: {lines[i].rstrip()}", flush=True)
print("\nN9-RECON7 DONE", flush=True)
