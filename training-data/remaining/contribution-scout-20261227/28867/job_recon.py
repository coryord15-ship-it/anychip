import os, subprocess, sys, json

def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"ERR {e}"

def tree(path, depth=2, prefix=""):
    out = []
    if not os.path.exists(path):
        return [f"MISSING {path}"]
    for name in sorted(os.listdir(path)):
        p = os.path.join(path, name)
        if os.path.isdir(p):
            out.append(f"{prefix}DIR  {name}")
            if depth > 1:
                out += tree(p, depth - 1, prefix + "  ")
        else:
            try:
                sz = os.path.getsize(p)
            except Exception:
                sz = -1
            out.append(f"{prefix}FILE {name} ({sz})")
    return out

print("=== tools versions ===")
for exe in (["git", "--version"], ["cmake", "--version"], ["ninja", "--version"]):
    print(exe[0], "->", run(exe).strip().split("\n")[0][:120])

print("=== D:\\tools listing ===")
print("\n".join(tree(r"D:\tools", depth=1)[:80]))

print("=== llamacpp-vulkan-current ===")
vk = r"D:\tools\llamacpp-vulkan-current"
print("\n".join(tree(vk, depth=1)[:60]))
for exe in ("llama-bench.exe", "test-backend-ops.exe", "llama-server.exe"):
    print(exe, "exists:", os.path.exists(os.path.join(vk, exe)))
tb = os.path.join(vk, "test-backend-ops.exe")
if os.path.exists(tb):
    print("--- test-backend-ops --help (first lines) ---")
    print(run([tb, "--help"], timeout=30)[:800])

print("=== ROCm SDK wheel dir ===")
sdk = r"D:\strata-test-20261220\.rocm-win"
print("\n".join(tree(sdk, depth=2)[:60]))

print("=== Program Files AMD ===")
print("\n".join(tree(r"C:\Program Files\AMD", depth=2)[:40]))

print("=== env HIP/ROCM ===")
for k in ("HIP_PATH", "ROCM_PATH", "HIP_PATH_7_17"):
    print(k, "=", os.environ.get(k))

print("=== processes (llama) ===")
print(run(["powershell", "-NoProfile", "-Command",
           "Get-Process | Where-Object {$_.ProcessName -like '*llama*'} | Select-Object ProcessName,Id | Format-Table -HideTableHeaders | Out-String"]).strip()[:400])

print("=== GPU names (CIM) ===")
print(run(["powershell", "-NoProfile", "-Command",
           "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"]).strip()[:400])
print("RECON DONE")
