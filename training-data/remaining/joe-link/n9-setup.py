# n9-setup.py -- N9 job A: clone PR #32395 branch + build a portable
# Vulkan dev toolchain INSIDE pr32395-build (no system installs),
# then configure llama.cpp (Vulkan) for llama-bench.
# ASCII only.
import os
import re
import subprocess
import sys
import urllib.request
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
SRC = os.path.join(ROOT, "src")
DEPS = os.path.join(ROOT, "deps")
HDR = os.path.join(DEPS, "Vulkan-Headers")
HDR_INST = os.path.join(DEPS, "vkheaders")
LDR = os.path.join(DEPS, "Vulkan-Loader")
LDR_BUILD = os.path.join(LDR, "build")
VK_INST = os.path.join(DEPS, "vk")
BRANCH = "20261116-vk-cm1-int8-mmq"
WANT_SHA = "b877052a7ff3042e7a42b996f424d86de526c9f6"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

os.makedirs(DEPS, exist_ok=True)


def run(cmd, cwd=None, timeout=1800, env=None):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd, timeout=timeout, env=env,
                       capture_output=True, text=True)
    tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    for line in tail[-12:]:
        print("   ", line, flush=True)
    print("    rc:", r.returncode, flush=True)
    return r.returncode


def clone(url, dest, branch=None, timeout=2400):
    if os.path.isdir(dest):
        print("exists, skip clone:", dest, flush=True)
        return 0
    cmd = ["git", "clone", "--depth", "1"]
    if branch:
        cmd += ["--branch", branch]
    cmd += [url, dest]
    return run(cmd, timeout=timeout)


# --- 1) PR branch source ---
rc = clone("https://github.com/Alex-JP-93/llama.cpp", SRC,
           branch=BRANCH)
if rc != 0:
    print("CLONE FAILED", flush=True)
    sys.exit(1)
r = subprocess.run(["git", "-C", SRC, "rev-parse", "HEAD"],
                   capture_output=True, text=True, timeout=60)
head = (r.stdout or "").strip()
print("src HEAD:", head, "match:", head == WANT_SHA, flush=True)
r = subprocess.run(["git", "-C", SRC, "log", "--oneline", "-3"],
                   capture_output=True, text=True, timeout=60)
print((r.stdout or "")[:400], flush=True)

# --- 2) Vulkan-Headers ---
rc = clone("https://github.com/KhronosGroup/Vulkan-Headers", HDR,
           branch="vulkan-sdk-1.4.321.0")
if rc != 0:
    print("headers tag clone failed, retry default branch",
          flush=True)
    rc = clone("https://github.com/KhronosGroup/Vulkan-Headers", HDR)
if rc != 0:
    print("HEADERS CLONE FAILED", flush=True)
    sys.exit(1)
if not os.path.isdir(os.path.join(HDR_INST, "include", "vulkan")):
    run(["cmake", "-S", HDR, "-B", os.path.join(HDR, "build"),
         "-DCMAKE_INSTALL_PREFIX=" + HDR_INST], timeout=600)
    run(["cmake", "--install", os.path.join(HDR, "build")],
        timeout=600)
print("headers installed:",
      os.path.isfile(os.path.join(HDR_INST, "include", "vulkan",
                                  "vulkan_core.h")), flush=True)

# --- 3) Vulkan-Loader (build vulkan-1.lib locally) ---
rc = clone("https://github.com/KhronosGroup/Vulkan-Loader", LDR,
           branch="vulkan-sdk-1.4.321.0")
if rc != 0:
    print("loader tag clone failed, retry default branch", flush=True)
    rc = clone("https://github.com/KhronosGroup/Vulkan-Loader", LDR)
if rc != 0:
    print("LOADER CLONE FAILED", flush=True)
    sys.exit(1)
lib_path = None
for cand in (os.path.join(LDR_BUILD, "loader", "Release",
                          "vulkan-1.lib"),
             os.path.join(LDR_BUILD, "loader", "vulkan-1.lib"),
             os.path.join(VK_INST, "lib", "vulkan-1.lib")):
    if os.path.isfile(cand):
        lib_path = cand
        break
if lib_path is None:
    run(["cmake", "-S", LDR, "-B", LDR_BUILD, "-G",
         "Visual Studio 17 2022", "-A", "x64",
         "-DVULKAN_HEADERS_INSTALL_DIR=" + HDR_INST,
         "-DCMAKE_INSTALL_PREFIX=" + VK_INST,
         "-DBUILD_TESTS=OFF"], timeout=900)
    run(["cmake", "--build", LDR_BUILD, "--config", "Release"],
        timeout=1800)
    run(["cmake", "--install", LDR_BUILD, "--config", "Release"],
        timeout=600)
    for cand in (os.path.join(LDR_BUILD, "loader", "Release",
                              "vulkan-1.lib"),
                 os.path.join(LDR_BUILD, "loader", "vulkan-1.lib"),
                 os.path.join(VK_INST, "lib", "vulkan-1.lib")):
        if os.path.isfile(cand):
            lib_path = cand
            break
print("vulkan-1.lib:", lib_path, flush=True)
if lib_path is None:
    print("LOADER BUILD FAILED - no vulkan-1.lib", flush=True)
    sys.exit(1)

# --- 4) glslc (shaderc prebuilt) or glslangValidator fallback ---
shader_dir = os.path.join(DEPS, "shaderc")
glslc = None
if os.path.isdir(shader_dir):
    for cur, dirs, files in os.walk(shader_dir):
        if "glslc.exe" in files:
            glslc = os.path.join(cur, "glslc.exe")
            break
if glslc is None:
    url = None
    try:
        req = urllib.request.Request(
            "https://storage.googleapis.com/shaderc/badges/"
            "build_link_windows_amd64_release.txt", headers=UA)
        txt = urllib.request.urlopen(req, timeout=60).read().decode(
            "utf-8", "replace")
        print("shaderc badge:", txt[:300], flush=True)
        m = re.search(r"https://\S+?\.zip", txt)
        if m:
            url = m.group(0)
    except Exception as e:
        print("badge fetch failed:", repr(e), flush=True)
    if url:
        zp = os.path.join(DEPS, "shaderc.zip")
        print("downloading", url, flush=True)
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=600) as resp, \
                open(zp, "wb") as f:
            while True:
                chunk = resp.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
        print("shaderc.zip bytes:", os.path.getsize(zp), flush=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(shader_dir)
        for cur, dirs, files in os.walk(shader_dir):
            if "glslc.exe" in files:
                glslc = os.path.join(cur, "glslc.exe")
                break
print("glslc:", glslc, flush=True)

glslang = None
if glslc is None:
    # fallback: glslang GitHub release zip
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/KhronosGroup/glslang/"
            "releases/latest", headers=UA)
        import json as _json
        rel = _json.loads(urllib.request.urlopen(
            req, timeout=60).read().decode("utf-8", "replace"))
        print("glslang latest:", rel.get("tag_name"), flush=True)
        for a in rel.get("assets", []):
            nm = a["name"].lower()
            if "windows" in nm and nm.endswith(".zip"):
                zp = os.path.join(DEPS, "glslang.zip")
                print("downloading", a["name"], flush=True)
                req2 = urllib.request.Request(
                    a["browser_download_url"], headers=UA)
                with urllib.request.urlopen(req2, timeout=600) \
                        as resp, open(zp, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 22)
                        if not chunk:
                            break
                        f.write(chunk)
                gdir = os.path.join(DEPS, "glslang")
                with zipfile.ZipFile(zp) as z:
                    z.extractall(gdir)
                for cur, dirs, files in os.walk(gdir):
                    if "glslangvalidator.exe" in [x.lower()
                                                  for x in files]:
                        glslang = os.path.join(
                            cur, "glslangValidator.exe")
                        break
                break
    except Exception as e:
        print("glslang fallback failed:", repr(e), flush=True)
print("glslangValidator:", glslang, flush=True)
if glslc is None and glslang is None:
    print("NO SHADER COMPILER AVAILABLE", flush=True)
    sys.exit(1)

# --- 5) configure llama.cpp ---
env = dict(os.environ)
tool_bin = os.path.dirname(glslc or glslang)
env["PATH"] = tool_bin + os.pathsep + env.get("PATH", "")
inc = os.path.join(HDR_INST, "include")
if not os.path.isfile(os.path.join(inc, "vulkan", "vulkan_core.h")):
    inc = os.path.join(HDR, "include")
cfg = ["cmake", "-S", SRC, "-B", os.path.join(ROOT, "build"),
       "-G", "Visual Studio 17 2022", "-A", "x64",
       "-DGGML_VULKAN=ON", "-DLLAMA_CURL=OFF",
       "-DVulkan_INCLUDE_DIR=" + inc,
       "-DVulkan_LIBRARY=" + lib_path]
rc = run(cfg, timeout=1200, env=env)
print("CONFIGURE rc:", rc, flush=True)
print("\nN9-SETUP DONE", flush=True)
