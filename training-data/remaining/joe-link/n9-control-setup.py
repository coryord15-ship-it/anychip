# n9-control-setup.py -- N9 control: fetch the PR's BASE commit
# (ggml-org master 1d2e880, no PR changes) into src-base and
# configure build-base with the identical local toolchain.
# ASCII only.
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
DEPS = os.path.join(ROOT, "deps")
HDR_INST = os.path.join(DEPS, "vkheaders")
LIB = os.path.join(DEPS, "vk", "lib", "vulkan-1.lib")
SHIM = os.path.join(DEPS, "glslc-shim", "glslc.exe")
SPV_DIR = os.path.join(DEPS, "SPIRV-Headers", "share", "cmake",
                       "SPIRV-Headers")
SRCB = os.path.join(ROOT, "src-base")
BUILDB = os.path.join(ROOT, "build-base")
SHA = "1d2e880bad3f4f2adced6c9f5a3ecf035f7f0f61"


def run(cmd, cwd=None, timeout=1800):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd, timeout=timeout,
                       capture_output=True, text=True)
    tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    for line in tail[-6:]:
        print("   ", line, flush=True)
    print("    rc:", r.returncode, flush=True)
    return r.returncode


if not os.path.isdir(SRCB):
    os.makedirs(SRCB, exist_ok=True)
    run(["git", "init", SRCB], timeout=120)
    run(["git", "-C", SRCB, "remote", "add", "origin",
         "https://github.com/ggml-org/llama.cpp"], timeout=120)
    rc = run(["git", "-C", SRCB, "fetch", "--depth", "1", "origin",
              SHA], timeout=2400)
    if rc != 0:
        print("FETCH FAILED", flush=True)
        sys.exit(1)
    run(["git", "-C", SRCB, "checkout", "FETCH_HEAD"], timeout=300)
r = subprocess.run(["git", "-C", SRCB, "rev-parse", "HEAD"],
                   capture_output=True, text=True, timeout=60)
print("src-base HEAD:", (r.stdout or "").strip(), flush=True)

if os.path.isdir(BUILDB):
    shutil.rmtree(BUILDB, ignore_errors=True)
cmd = ["cmake", "-S", SRCB, "-B", BUILDB,
       "-G", "Visual Studio 17 2022", "-A", "x64",
       "-DGGML_VULKAN=ON", "-DLLAMA_CURL=OFF",
       "-DVulkan_INCLUDE_DIR=" + os.path.join(HDR_INST, "include"),
       "-DVulkan_LIBRARY=" + LIB,
       "-DVulkan_GLSLC_EXECUTABLE=" + SHIM,
       "-DSPIRV-Headers_DIR=" + SPV_DIR]
r = subprocess.run(cmd, timeout=1200, capture_output=True,
                   text=True)
out = (r.stdout or "") + (r.stderr or "")
for line in out.splitlines():
    low = line.lower()
    if any(k in low for k in ("supported", "error", "vulkan found")):
        print("   ", line, flush=True)
print("CONFIGURE rc:", r.returncode, flush=True)
print("\nN9-CONTROL-SETUP DONE", flush=True)
