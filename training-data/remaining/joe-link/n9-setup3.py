# n9-setup3.py -- N9 job A3: fetch real glslc via the current shaderc
# badge (build_link_windows_vs2017_release.html), then configure.
# ASCII only. Everything stays inside pr32395-build.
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
HDR_INST = os.path.join(DEPS, "vkheaders")
LIB = os.path.join(DEPS, "vk", "lib", "vulkan-1.lib")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def find_exe(root, name):
    name = name.lower()
    for cur, dirs, files in os.walk(root):
        for f in files:
            if f.lower() == name:
                return os.path.join(cur, f)
    return None


glslc = find_exe(os.path.join(DEPS, "shaderc"), "glslc.exe")
if glslc is None:
    try:
        req = urllib.request.Request(
            "https://storage.googleapis.com/shaderc/badges/"
            "build_link_windows_vs2017_release.html", headers=UA)
        txt = urllib.request.urlopen(req, timeout=60).read().decode(
            "utf-8", "replace")
        print("badge page:", txt[:400], flush=True)
        m = re.search(r"https://[^\s\"'<>]+?\.zip", txt)
        print("zip url:", m.group(0) if m else None, flush=True)
        if m:
            zp = os.path.join(DEPS, "shaderc.zip")
            req2 = urllib.request.Request(m.group(0), headers=UA)
            with urllib.request.urlopen(req2, timeout=900) as resp, \
                    open(zp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
            print("shaderc.zip bytes:", os.path.getsize(zp),
                  flush=True)
            out = os.path.join(DEPS, "shaderc")
            with zipfile.ZipFile(zp) as z:
                z.extractall(out)
            glslc = find_exe(out, "glslc.exe")
    except Exception as e:
        print("shaderc fetch failed:", repr(e), flush=True)
print("glslc:", glslc, flush=True)
if glslc is None:
    print("STILL NO GLSLC", flush=True)
    sys.exit(1)
r = subprocess.run([glslc, "--version"], capture_output=True,
                   text=True, timeout=60)
print("glslc version:\n", (r.stdout or "") + (r.stderr or ""),
      flush=True)

env = dict(os.environ)
env["PATH"] = os.path.dirname(glslc) + os.pathsep + env.get("PATH", "")
cmd = ["cmake", "-S", SRC, "-B", os.path.join(ROOT, "build"),
       "-G", "Visual Studio 17 2022", "-A", "x64",
       "-DGGML_VULKAN=ON", "-DLLAMA_CURL=OFF",
       "-DVulkan_INCLUDE_DIR=" + os.path.join(HDR_INST, "include"),
       "-DVulkan_LIBRARY=" + LIB,
       "-DVulkan_GLSLC_EXECUTABLE=" + glslc]
print("+", " ".join(cmd), flush=True)
r = subprocess.run(cmd, timeout=1200, env=env, capture_output=True,
                   text=True)
out = (r.stdout or "") + (r.stderr or "")
for line in out.splitlines():
    low = line.lower()
    if any(k in low for k in ("vulkan", "glslc", "supported",
                              "error", "coopmat", "shader")):
        print("   ", line, flush=True)
print("CONFIGURE rc:", r.returncode, flush=True)
print("\nN9-SETUP3 DONE", flush=True)
