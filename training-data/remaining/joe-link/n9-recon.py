# n9-recon.py -- N9 (PR #32395 build): toolchain + Vulkan SDK recon.
# ASCII only. Read-only.
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

for tool in ("git", "cmake", "ninja", "cl", "clang", "glslc",
             "glslangValidator"):
    print(f"{tool}: {shutil.which(tool)}", flush=True)

for cmd in (["git", "--version"], ["cmake", "--version"],
            ["ninja", "--version"]):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=30)
        print(cmd[0], "->",
              ((r.stdout or r.stderr) or "").splitlines()[0]
              if (r.stdout or r.stderr) else "(no output)",
              flush=True)
    except Exception as e:
        print(cmd[0], "failed:", repr(e), flush=True)

print("\n=== Visual Studio (vswhere) ===", flush=True)
vswhere = (r"C:\Program Files (x86)\Microsoft Visual Studio"
           r"\Installer\vswhere.exe")
if os.path.isfile(vswhere):
    for args in (["-all", "-property", "installationPath"],
                 ["-all", "-property", "displayName"]):
        r = subprocess.run([vswhere] + args, capture_output=True,
                           text=True, timeout=30)
        print(args[-1], ":", (r.stdout or "").strip(), flush=True)
    r = subprocess.run([vswhere, "-latest", "-products", "*",
                        "-requires",
                        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                        "-property", "installationPath"],
                       capture_output=True, text=True, timeout=30)
    print("VC tools install:", (r.stdout or "").strip(), flush=True)
else:
    print("no vswhere", flush=True)

print("\n=== Vulkan SDK ===", flush=True)
print("VULKAN_SDK env:", os.environ.get("VULKAN_SDK"), flush=True)
for base in (r"C:\VulkanSDK",):
    if os.path.isdir(base):
        for e in sorted(os.listdir(base)):
            print("  ", os.path.join(base, e), flush=True)
    else:
        print(base, "missing", flush=True)
for cand in (r"C:\VulkanSDK\1.4.321.0\Bin\glslc.exe",
             r"C:\VulkanSDK\1.4.309.0\Bin\glslc.exe",
             r"C:\VulkanSDK\1.3.290.0\Bin\glslc.exe"):
    print(cand, "exists:", os.path.isfile(cand), flush=True)
# registry hint
try:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-ChildItem 'HKLM:\\SOFTWARE\\Khronos\\Vulkan' "
         "-ErrorAction SilentlyContinue | Select-Object -Expand "
         "Name; (Get-ItemProperty 'HKLM:\\SOFTWARE\\Khronos"
         "\\Vulkan' -ErrorAction SilentlyContinue) | Out-String"],
        capture_output=True, text=True, timeout=30)
    print("registry:", (r.stdout or "")[:500], flush=True)
except Exception as e:
    print("registry check failed:", repr(e), flush=True)

print("\n=== disks ===", flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-PSDrive -PSProvider FileSystem | ForEach-Object { "
     "'{0}: free {1:N1} GB' -f $_.Name, ($_.Free/1GB) }"],
    capture_output=True, text=True, timeout=30)
print(r.stdout, flush=True)

print("\n=== moe-arm2 tree ===", flush=True)
WORK = r"D:\YourProject\moe-arm2"
for e in sorted(os.listdir(WORK)):
    print("  ", e, flush=True)
print("pr32395-build exists:", os.path.isdir(
    os.path.join(WORK, "pr32395-build")), flush=True)

print("\n=== PR branch reachability ===", flush=True)
try:
    r = subprocess.run(
        ["git", "ls-remote",
         "https://github.com/Alex-JP-93/llama.cpp",
         "refs/heads/20261116-vk-cm1-int8-mmq"],
        capture_output=True, text=True, timeout=120)
    print("rc:", r.returncode, flush=True)
    print((r.stdout or "")[:300], flush=True)
    print((r.stderr or "")[:300], flush=True)
except Exception as e:
    print("ls-remote failed:", repr(e), flush=True)

print("\nN9-RECON DONE", flush=True)
