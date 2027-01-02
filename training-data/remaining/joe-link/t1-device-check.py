# t1-device-check.py -- Bob batch #17, T1: device
# check after Cory enabled the Ryzen iGPU in BIOS.
# Read-only: no load, no changes.
# - llama-bench + llama-cli --list-devices verbatim
# - Win32_VideoController status dump
# - monitor -> adapter PnP parentage (mirrors
#   confirm1-displays2.py)
# - GPU counters: aggregate + per-instance (the
#   iGPU may shift the idle baseline; record, do
#   not judge against the old 624/83 alone)
# - gate record: RAM free, LM loaded, llama procs
# ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
BENCH = os.path.join(VK, "llama-bench.exe")
CLI = os.path.join(VK, "llama-cli.exe")
LM = "http://127.0.0.1:1298"


def run(cmd, timeout=180):
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=timeout)
    return ((r.stdout or "") + (r.stderr or "")).strip(), \
        r.returncode


def ps_out(cmd, timeout=180):
    out, _ = run(["powershell", "-NoProfile", "-Command", cmd],
                 timeout=timeout)
    return out


def http(path, timeout=15):
    req = urllib.request.Request(LM + path)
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

    walk(http("/api/v0/models"))
    return found


def ram_free_gb():
    out = ps_out(
        "(Get-CimInstance Win32_OperatingSystem) | "
        "ForEach-Object { '{0:N1}' -f "
        "($_.FreePhysicalMemory/1MB) }", timeout=60)
    try:
        return float(out.strip().splitlines()[-1].replace(",", ""))
    except Exception:
        return -1.0


def llama_procs():
    out, _ = run(["tasklist"], timeout=60)
    low = out.lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in low]


print("=== GATE RECORD (T1, read-only) ===", flush=True)
try:
    loaded = lm_loaded()
except Exception as e:
    loaded = f"ERR {e!r}"
ram = ram_free_gb()
procs = llama_procs()
print(f"LM loaded: {loaded}; RAM free {ram:.1f} GB; "
      f"llama procs: {procs or '(none)'}", flush=True)
hard_ok = (loaded == [] and ram > 8.0 and not procs)
print(f"GATE T1 hard conditions: "
      f"{'PASS' if hard_ok else 'FAIL'}", flush=True)

print("\n=== GPU counters (aggregate) ===", flush=True)
print(ps_out(
    "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
    "Dedicated Usage').CounterSamples | "
    "Measure-Object -Property CookedValue -Sum; "
    "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
    "Shared Usage').CounterSamples | "
    "Measure-Object -Property CookedValue -Sum; "
    "'DED_MB=' + [math]::Round($d.Sum/1MB,1); "
    "'SHR_MB=' + [math]::Round($s.Sum/1MB,1)", timeout=60),
    flush=True)

print("\n=== GPU counters (per instance) ===", flush=True)
print(ps_out(
    "(Get-Counter '\\GPU Adapter Memory(*)\\"
    "Dedicated Usage').CounterSamples | "
    "ForEach-Object { 'DED ' + $_.InstanceName + ' = ' + "
    "[math]::Round($_.CookedValue/1MB,1) }; "
    "(Get-Counter '\\GPU Adapter Memory(*)\\"
    "Shared Usage').CounterSamples | "
    "ForEach-Object { 'SHR ' + $_.InstanceName + ' = ' + "
    "[math]::Round($_.CookedValue/1MB,1) }", timeout=60),
    flush=True)

print("\n=== llama-bench --list-devices (VERBATIM) ===",
      flush=True)
out, rc = run([BENCH, "--list-devices"], timeout=120)
print(out, flush=True)
print(f"[rc={rc}]", flush=True)

print("\n=== llama-cli --list-devices (VERBATIM) ===",
      flush=True)
out, rc = run([CLI, "--list-devices"], timeout=120)
print(out, flush=True)
print(f"[rc={rc}]", flush=True)

print("\n=== llama-bench --help: device lines ===",
      flush=True)
out, _ = run([BENCH, "--help"], timeout=120)
for ln in out.splitlines():
    if "device" in ln.lower():
        print(ln, flush=True)

print("\n=== Win32_VideoController (VERBATIM) ===",
      flush=True)
print(ps_out(
    "Get-CimInstance Win32_VideoController | "
    "ForEach-Object { $_.Name + ' | Status: ' + "
    "$_.Status + ' | PNP: ' + $_.PNPDeviceId + "
    "' | Driver: ' + $_.DriverVersion + "
    "' | AdapterRAM: ' + $_.AdapterRAM }", timeout=60),
    flush=True)

print("\n=== Monitor PnP parents ===", flush=True)
print(ps_out(
    "Get-PnpDevice -Class Monitor | "
    "ForEach-Object { $p = (Get-PnpDeviceProperty "
    "-InstanceId $_.InstanceId -KeyName "
    "'DEVPKEY_Device_Parent').Data; "
    "$_.InstanceId + ' | status ' + $_.Status + "
    "' | parent: ' + $p }", timeout=120), flush=True)

print("\n=== Display-class devices (adapters) ===",
      flush=True)
print(ps_out(
    "Get-PnpDevice -Class Display | "
    "ForEach-Object { $_.InstanceId + ' | ' + "
    "$_.FriendlyName + ' | status ' + $_.Status }",
    timeout=60), flush=True)

print("\n=== final state ===", flush=True)
print("llama procs:", llama_procs() or "(none)", flush=True)
try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("T1 DEVICE CHECK DONE", flush=True)
