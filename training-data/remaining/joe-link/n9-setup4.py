# n9-setup4.py -- N9 job A5: install SPIRV-Headers locally, then
# configure llama.cpp fresh. ASCII only. Inside pr32395-build.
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
SPV = os.path.join(DEPS, "SPIRV-Headers")
SPV_INST = os.path.join(DEPS, "spirv-headers")


def run(cmd, timeout=1200):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, timeout=timeout, capture_output=True,
                       text=True)
    tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    for line in tail[-8:]:
        print("   ", line, flush=True)
    print("    rc:", r.returncode, flush=True)
    return r.returncode


if not os.path.isdir(SPV):
    run(["git", "clone", "--depth", "1",
         "https://github.com/KhronosGroup/SPIRV-Headers", SPV],
        timeout=1200)
if not os.path.isdir(SPV_INST):
    run(["cmake", "-S", SPV, "-B", os.path.join(SPV, "build"),
         "-DCMAKE_INSTALL_PREFIX=" + SPV_INST], timeout=600)
    run(["cmake", "--install", os.path.join(SPV, "build")],
        timeout=600)
cfg_dir = None
for cur, dirs, files in os.walk(SPV_INST):
    if "SPIRV-HeadersConfig.cmake" in files:
        cfg_dir = cur
        break
print("SPIRV-Headers config dir:", cfg_dir, flush=True)
if cfg_dir is None:
    print("SPIRV-HEADERS INSTALL FAILED", flush=True)
    sys.exit(1)

BUILD = os.path.join(ROOT, "build")
if os.path.isdir(BUILD):
    shutil.rmtree(BUILD, ignore_errors=True)
    print("wiped old build dir", flush=True)

cmd = ["cmake", "-S", SRC, "-B", BUILD,
       "-G", "Visual Studio 17 2022", "-A", "x64",
       "-DGGML_VULKAN=ON", "-DLLAMA_CURL=OFF",
       "-DVulkan_INCLUDE_DIR=" + os.path.join(HDR_INST, "include"),
       "-DVulkan_LIBRARY=" + LIB,
       "-DVulkan_GLSLC_EXECUTABLE=" + SHIM,
       "-DSPIRV-Headers_DIR=" + cfg_dir]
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
print("\nN9-SETUP4 DONE", flush=True)
