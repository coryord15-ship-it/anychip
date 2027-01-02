# n9-setup2.py -- N9 job A2: get a shader compiler (glslc via shaderc
# badge .html, else glslang RELEASE zip), then configure llama.cpp.
# ASCII only. Everything stays inside pr32395-build\deps.
import json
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

r = subprocess.run(["git", "-C", SRC, "rev-parse", "HEAD"],
                   capture_output=True, text=True, timeout=60)
print("src HEAD:", (r.stdout or "").strip(), flush=True)
print("vulkan-1.lib exists:", os.path.isfile(LIB), flush=True)


def download(url, dest, timeout=900):
    print("downloading", url, flush=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp, \
            open(dest, "wb") as f:
        while True:
            chunk = resp.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    print("  bytes:", os.path.getsize(dest), flush=True)


def find_exe(root, name):
    name = name.lower()
    for cur, dirs, files in os.walk(root):
        for f in files:
            if f.lower() == name:
                return os.path.join(cur, f)
    return None


# --- try shaderc badge .html ---
glslc = find_exe(os.path.join(DEPS, "shaderc"), "glslc.exe")
if glslc is None:
    for badge in ("build_link_windows_amd64_release.html",
                  "build_link_windows_x64_release.html"):
        try:
            req = urllib.request.Request(
                "https://storage.googleapis.com/shaderc/badges/"
                + badge, headers=UA)
            txt = urllib.request.urlopen(req, timeout=60).read(
            ).decode("utf-8", "replace")
            print("badge", badge, ":", txt[:300], flush=True)
            m = re.search(r"https://[^\s\"']+?\.zip", txt)
            if m:
                zp = os.path.join(DEPS, "shaderc.zip")
                download(m.group(0), zp)
                out = os.path.join(DEPS, "shaderc")
                with zipfile.ZipFile(zp) as z:
                    z.extractall(out)
                glslc = find_exe(out, "glslc.exe")
                break
        except Exception as e:
            print("badge", badge, "failed:", repr(e), flush=True)
print("glslc:", glslc, flush=True)

# --- glslang RELEASE asset ---
glslang = find_exe(os.path.join(DEPS, "glslang"), "glslangValidator.exe")
if glslc is None and glslang is None:
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/KhronosGroup/glslang/"
            "releases/latest", headers=UA)
        rel = json.loads(urllib.request.urlopen(req, timeout=60
                                                ).read().decode(
                                                    "utf-8", "replace"))
        print("glslang latest:", rel.get("tag_name"), flush=True)
        pick = None
        for a in rel.get("assets", []):
            nm = a["name"].lower()
            if "windows" in nm and "release" in nm and \
                    nm.endswith(".zip"):
                pick = a
                break
        print("pick:", pick["name"] if pick else None, flush=True)
        if pick:
            zp = os.path.join(DEPS, "glslang-rel.zip")
            download(pick["browser_download_url"], zp)
            out = os.path.join(DEPS, "glslang")
            with zipfile.ZipFile(zp) as z:
                z.extractall(out)
            glslang = find_exe(out, "glslangValidator.exe")
    except Exception as e:
        print("glslang fallback failed:", repr(e), flush=True)
print("glslangValidator:", glslang, flush=True)

tool = glslc or glslang
if tool is None:
    print("NO SHADER COMPILER AVAILABLE", flush=True)
    sys.exit(1)
r = subprocess.run([tool, "--version"], capture_output=True,
                   text=True, timeout=60)
print("tool version:", ((r.stdout or "") + (r.stderr or "")
                        ).strip().splitlines()[:2], flush=True)

# --- configure ---
env = dict(os.environ)
env["PATH"] = os.path.dirname(tool) + os.pathsep + env.get("PATH", "")
inc = os.path.join(HDR_INST, "include")
cmd = ["cmake", "-S", SRC, "-B", os.path.join(ROOT, "build"),
       "-G", "Visual Studio 17 2022", "-A", "x64",
       "-DGGML_VULKAN=ON", "-DLLAMA_CURL=OFF",
       "-DVulkan_INCLUDE_DIR=" + inc,
       "-DVulkan_LIBRARY=" + LIB]
print("+", " ".join(cmd), flush=True)
r = subprocess.run(cmd, timeout=1200, env=env, capture_output=True,
                   text=True)
tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
for line in tail[-25:]:
    print("   ", line, flush=True)
print("CONFIGURE rc:", r.returncode, flush=True)
print("\nN9-SETUP2 DONE", flush=True)
