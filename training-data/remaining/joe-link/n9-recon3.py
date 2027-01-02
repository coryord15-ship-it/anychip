# n9-recon3.py -- list glslang extract + grep ggml-vulkan cmake for
# the shader-compiler names this branch accepts. ASCII only.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

G = r"D:\YourProject\moe-arm2\pr32395-build\deps\glslang"
for cur, dirs, files in os.walk(G):
    for f in files:
        print(os.path.join(cur, f), flush=True)

S = r"D:\YourProject\moe-arm2\pr32395-build\deps\shaderc"
print("shaderc dir exists:", os.path.isdir(S), flush=True)

cm = (r"D:\YourProject\moe-arm2\pr32395-build\src\ggml\src"
      r"\ggml-vulkan\CMakeLists.txt")
print("\n=== ggml-vulkan CMakeLists shader-compiler lines ===",
      flush=True)
with open(cm, errors="replace") as f:
    for i, line in enumerate(f, 1):
        low = line.lower()
        if any(k in low for k in ("glslc", "glslang", "vulkan",
                                  "volk")):
            print(f"{i}: {line.rstrip()}", flush=True)

print("\nN9-RECON3 DONE", flush=True)
