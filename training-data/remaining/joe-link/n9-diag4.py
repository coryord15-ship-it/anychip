# n9-diag4.py -- run ONE real shaders-gen style command through the
# shim, verbatim, and inspect rc / spv / stderr / depfile.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SHIM = (r"D:\YourProject\moe-arm2\pr32395-build\deps\glslc-shim"
        r"\glslc.exe")
SRCF = (r"D:\YourProject\moe-arm2\pr32395-build\src\ggml\src"
        r"\ggml-vulkan\vulkan-shaders\dequant_q5_1.comp")
SPV = (r"D:\YourProject\moe-arm2\pr32395-build\deps"
       r"\diag4.spv")
DEP = SPV + ".d"
for p in (SPV, DEP):
    if os.path.isfile(p):
        os.remove(p)
cmd = [SHIM, "-fshader-stage=compute", "--target-env=vulkan1.2",
       SRCF, "-o", SPV, "-O", "-MD", "-MF", DEP,
       "-DDATA_A_Q5_1=1", "-DD_TYPE=float16_t",
       "-DFLOAT_TYPE=float", "-DFLOAT_TYPEV2=vec2"]
print("CMD:", cmd, flush=True)
r = subprocess.run(cmd, capture_output=True, text=True,
                   timeout=300)
print("rc:", r.returncode, flush=True)
print("spv exists:", os.path.isfile(SPV),
      os.path.getsize(SPV) if os.path.isfile(SPV) else None,
      flush=True)
print("dep exists:", os.path.isfile(DEP), flush=True)
if os.path.isfile(DEP):
    with open(DEP, errors="replace") as f:
        print("dep content:", f.read()[:400], flush=True)
print("stdout:", (r.stdout or "")[:400], flush=True)
print("stderr:", (r.stderr or "")[:800], flush=True)
print("\nN9-DIAG4 DONE", flush=True)
