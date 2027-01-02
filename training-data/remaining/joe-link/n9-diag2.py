# n9-diag2.py -- interrogate the shim: file-out mode, stdout mode,
# and glslang-to-preexisting-tmpfile. ASCII only.
import os
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SHIM = (r"D:\YourProject\moe-arm2\pr32395-build\deps\glslc-shim"
        r"\glslc.exe")
GLSLANG = (r"D:\YourProject\moe-arm2\pr32395-build\deps\glslang"
           r"\bin\glslang.exe")
FEAT = (r"D:\YourProject\moe-arm2\pr32395-build\src\ggml\src"
        r"\ggml-vulkan\vulkan-shaders\feature-tests\coopmat.comp")
OUT = r"D:\YourProject\moe-arm2\pr32395-build\deps\diag2-out.spv"

print("== shim, file-out ==", flush=True)
if os.path.isfile(OUT):
    os.remove(OUT)
r = subprocess.run([SHIM, "-fshader-stage=compute",
                    "--target-env=vulkan1.3", FEAT, "-o", OUT],
                   capture_output=True, timeout=300)
print("rc:", r.returncode, "spv:",
      os.path.getsize(OUT) if os.path.isfile(OUT) else None,
      flush=True)
print("stdout:", (r.stdout or b"")[:300], flush=True)
print("stderr:", (r.stderr or b"")[:300], flush=True)

print("\n== shim, stdout-out ==", flush=True)
r = subprocess.run([SHIM, "-o", "-", "-fshader-stage=compute",
                    "--target-env=vulkan1.3", FEAT],
                   capture_output=True, timeout=300)
print("rc:", r.returncode, "stdout bytes:", len(r.stdout or b""),
      flush=True)
print("stdout head repr:", repr((r.stdout or b"")[:200]),
      flush=True)
print("stderr:", (r.stderr or b"")[:300], flush=True)

print("\n== glslang to pre-existing temp file ==", flush=True)
fd, tmp = tempfile.mkstemp(prefix="gls", suffix=".tmp")
os.close(fd)
print("tmp:", tmp, "pre-size:", os.path.getsize(tmp), flush=True)
r = subprocess.run([GLSLANG, "-V", "--target-env", "vulkan1.3",
                    "-S", "comp", "-o", tmp, FEAT],
                   capture_output=True, text=True, timeout=300)
print("rc:", r.returncode, "post-size:", os.path.getsize(tmp),
      flush=True)
print("stdout:", (r.stdout or "")[:300], flush=True)
print("stderr:", (r.stderr or "")[:300], flush=True)
os.remove(tmp)

print("\nN9-DIAG2 DONE", flush=True)
