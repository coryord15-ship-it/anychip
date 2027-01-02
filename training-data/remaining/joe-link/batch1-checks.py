# batch1-checks.py -- Batch 1 item 1 (Bob #2 + #3):
# READ-ONLY driver / device checks.
#  - b12843 llama-bench --list-devices: which device is
#    the 9070 XT, do matrix cores / coopmat show?
#  - vulkaninfo driverVersion if the tool exists.
#  - Adrenalin version from registry, if readable.
#  - One gated tg128 spot run to prove which physical
#    GPU tonight's Vulkan runs land on (device line +
#    dedicated VRAM ~15 GB = the 9070 XT, not the iGPU).
# Question: is the driver at/above the level where
# llama.cpp's big 128x128 Vulkan prefill tile is on
# (Bob: Vulkan driverVersion >= 2.0.416 / Adrenalin
# 26.10.1, PR #31587)? NO driver changes. ASCII only.
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
BENCH = os.path.join(VK, "llama-bench.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"


def http(base, path, timeout=15):
    req = urllib.request.Request(base + path)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def lm_loaded():
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                found.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    try:
        walk(http(LM, "/api/v0/models"))
    except Exception as e:
        print("  LM API unreachable:", repr(e), flush=True)
    return found


def ram_free_gb():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    try:
        return float((r.stdout or "0").strip().replace(",", ""))
    except ValueError:
        return -1.0


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=45)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def run(cmd, timeout=120, cwd=None):
    print("cmd:", " ".join(cmd), flush=True)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        out = (r.stdout or "") + (r.stderr or "")
        print(f"rc={r.returncode}", flush=True)
        return out
    except subprocess.TimeoutExpired:
        print("TIMEOUT", flush=True)
        return ""
    except Exception as e:
        print("ERR", repr(e), flush=True)
        return ""


print("=== state ===", flush=True)
print("LM loaded:", lm_loaded() or "(none)", flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)

print("\n=== llama-bench --list-devices (b12843) ===",
      flush=True)
out = run([BENCH, "--list-devices"], timeout=120, cwd=VK)
print(out[-6000:], flush=True)

print("\n=== vulkaninfo ===", flush=True)
w = run(["where", "vulkaninfo"], timeout=60)
cands = [ln.strip() for ln in w.splitlines()
         if ln.strip().lower().endswith("vulkaninfo.exe")]
if not cands:
    import glob
    cands = glob.glob(r"C:\VulkanSDK\*\Bin\vulkaninfo.exe")
print("vulkaninfo candidates:", cands, flush=True)
if cands:
    out = run([cands[0], "--summary"], timeout=120)
    keep = []
    for line in out.splitlines():
        low = line.lower()
        if any(k in low for k in ("devicename", "driverversion",
                                  "drivername", "driverinfo",
                                  "apiversion", "vendorid",
                                  "devicetype", "radeon",
                                  "gpu id")):
            keep.append(line.rstrip())
    print("\n".join(keep[:80]), flush=True)
    m = re.search(r"driverVersion\s*=\s*(\d+)", out)
    if m:
        v = int(m.group(1))
        major = v >> 22
        minor = (v >> 12) & 0x3FF
        patch = v & 0xFFF
        print(f"driverVersion raw={v} hex={v:#x} decoded "
              f"(VK_VERSION) = {major}.{minor}.{patch}",
              flush=True)
        print("Bob criterion >= 2.0.416:",
              (major, minor, patch) >= (2, 0, 416),
              flush=True)
else:
    print("vulkaninfo NOT FOUND on this box", flush=True)

print("\n=== registry: driver / Adrenalin versions ===",
      flush=True)
ps = r"""
$classRoot = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
Get-ChildItem $classRoot -ErrorAction SilentlyContinue | ForEach-Object {
  $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue
  if ($p.DriverDesc) {
    "ADAPTER: {0} | DriverVersion={1} | RadeonSoftwareVersion={2}" -f $p.DriverDesc, $p.DriverVersion, $p.RadeonSoftwareVersion
  }
}
$cn = Get-ItemProperty 'HKLM:\SOFTWARE\AMD\CN' -ErrorAction SilentlyContinue
if ($cn) { "AMD CN key: " + (($cn.PSObject.Properties | Where-Object { $_.Name -notlike 'PS*' } | ForEach-Object { "{0}={1}" -f $_.Name, $_.Value }) -join '; ') }
$vc = Get-CimInstance Win32_VideoController | ForEach-Object { "WMI VideoController: {0} | {1}" -f $_.Name, $_.DriverVersion }
$vc
"""
r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                   capture_output=True, text=True, timeout=120)
print((r.stdout or "")[:4000], flush=True)
if r.stderr:
    print("PS stderr:", r.stderr[:500], flush=True)

print("\n=== gated tg128 spot run (device proof) ===",
      flush=True)
loaded = lm_loaded()
gpu0 = gpu_mem()
ram0 = ram_free_gb()
print(f"gate: LM loaded={loaded or '(none)'} RAM={ram0} "
      f"GPU={gpu0}", flush=True)
if not loaded and ram0 > 8.0 and gpu0 and gpu0[1] < 400 \
        and gpu0[0] < 2500:
    out = run([BENCH, "-m", Q3, "-ngl", "99", "-fa", "1",
               "-ctk", "q8_0", "-ctv", "q8_0", "-p", "512",
               "-n", "32", "-r", "1"], timeout=600, cwd=VK)
    for line in out.splitlines():
        low = line.lower()
        if any(k in low for k in ("vulkan", "radeon", "device",
                                  "tg128", "pp512", "offload",
                                  "buffer size")):
            print("  |", line.rstrip()[:220], flush=True)
    print("GPU after spot run:", gpu_mem(), flush=True)
else:
    print("GATE FAIL -- spot run skipped", flush=True)

print("\nfinal: LM loaded:", lm_loaded() or "(none)",
      flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)
print("BATCH1-CHECKS DONE", flush=True)
