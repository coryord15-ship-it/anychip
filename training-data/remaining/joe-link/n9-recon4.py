# n9-recon4.py -- how does vulkan-shaders-gen invoke glslc?
# Print the relevant lines of vulkan-shaders-gen.cpp. ASCII only.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

base = (r"D:\YourProject\moe-arm2\pr32395-build\src\ggml\src"
        r"\ggml-vulkan\vulkan-shaders")
for name in os.listdir(base):
    if "gen" in name.lower():
        print("file:", name, flush=True)
p = os.path.join(base, "vulkan-shaders-gen.cpp")
if os.path.isfile(p):
    with open(p, errors="replace") as f:
        lines = f.readlines()
    for i, line in enumerate(lines, 1):
        low = line.lower()
        if any(k in low for k in ("glslc", "target-env",
                                  "fshader", "system(", "exec",
                                  "command")):
            print(f"{i}: {line.rstrip()}", flush=True)
print("\nN9-RECON4 DONE", flush=True)
