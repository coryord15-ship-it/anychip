# n9-diag.py -- run glslang directly on the coopmat feature shader
# with several arg shapes; print rc + full output. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GLSLANG = (r"D:\YourProject\moe-arm2\pr32395-build\deps\glslang"
           r"\bin\glslang.exe")
FEAT = (r"D:\YourProject\moe-arm2\pr32395-build\src\ggml\src"
        r"\ggml-vulkan\vulkan-shaders\feature-tests\coopmat.comp")
OUT = r"D:\YourProject\moe-arm2\pr32395-build\deps\diag-out.spv"

print("=== feature shader head ===", flush=True)
with open(FEAT, errors="replace") as f:
    print(f.read()[:800], flush=True)

variants = [
    ["-V", "--target-env", "vulkan1.3", "-S", "comp", "-o", OUT,
     FEAT],
    ["-V", "--target-env=vulkan1.3", "-o", OUT, FEAT],
    ["-V", "--target-env", "vulkan1.3", "-o", OUT, FEAT],
    ["--target-env", "vulkan1.3", "-V", "-S", "comp", "-o", OUT,
     FEAT],
]
for v in variants:
    if os.path.isfile(OUT):
        os.remove(OUT)
    r = subprocess.run([GLSLANG] + v, capture_output=True,
                       text=True, timeout=300)
    print("\nARGS:", v, flush=True)
    print("rc:", r.returncode, "out.spv:",
          os.path.getsize(OUT) if os.path.isfile(OUT) else None,
          flush=True)
    print("stdout:", (r.stdout or "")[:900], flush=True)
    print("stderr:", (r.stderr or "")[:400], flush=True)

print("\nN9-DIAG DONE", flush=True)
