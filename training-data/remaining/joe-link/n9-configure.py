# n9-configure.py -- N9 job A6: configure llama.cpp with all local
# deps resolved. ASCII only.
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
SRC = os.path.join(ROOT, "src")
DEPS = os.path.join(ROOT, "deps")
HDR_INST = os.path.join(DEPS, "vkheaders")
LIB = os.path.join(DEPS, "vk", "lib", "vulkan-1.lib")
SHIM = os.path.join(DEPS, "glslc-shim", "glslc.exe")
SPV_DIR = os.path.join(DEPS, "SPIRV-Headers", "share", "cmake",
                       "SPIRV-Headers")
print("SPIRV cfg exists:", os.path.isfile(
    os.path.join(SPV_DIR, "SPIRV-HeadersConfig.cmake")), flush=True)

BUILD = os.path.join(ROOT, "build")
if os.path.isdir(BUILD):
    shutil.rmtree(BUILD, ignore_errors=True)
cmd = ["cmake", "-S", SRC, "-B", BUILD,
       "-G", "Visual Studio 17 2022", "-A", "x64",
       "-DGGML_VULKAN=ON", "-DLLAMA_CURL=OFF",
       "-DVulkan_INCLUDE_DIR=" + os.path.join(HDR_INST, "include"),
       "-DVulkan_LIBRARY=" + LIB,
       "-DVulkan_GLSLC_EXECUTABLE=" + SHIM,
       "-DSPIRV-Headers_DIR=" + SPV_DIR]
print("+", " ".join(cmd), flush=True)
r = subprocess.run(cmd, timeout=1200, capture_output=True,
                   text=True)
out = (r.stdout or "") + (r.stderr or "")
for line in out.splitlines():
    low = line.lower()
    if any(k in low for k in ("vulkan", "glslc", "supported",
                              "error", "coopmat", "shader",
                              "spirv")):
        print("   ", line, flush=True)
print("CONFIGURE rc:", r.returncode, flush=True)
if r.returncode != 0:
    print("FULL TAIL:\n", out[-1800:], flush=True)
print("\nN9-CONFIGURE DONE", flush=True)
