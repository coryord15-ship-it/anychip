# t5-recon.py -- Bob T5 step 1: verify starting state
# after Cory disabled the iGPU in Device Manager.
# - Win32_VideoController status for both adapters
# - llama-bench --list-devices (b12843), verbatim
# - idle GPU memory baseline: per-instance + aggregate
# - GPU clock source hunt (amdsmi in the ROCm venv,
#   amd-smi.exe under Program Files\AMD\ROCm)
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
LM = "http://127.0.0.1:1298"
VENV_PY = (r"D:\YourProject\gpu-driver-research\windows"
           r"\venv-rocm10\Scripts\python.exe")


def ps(cmd, timeout=60):
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        cmd], capture_output=True, text=True,
                       timeout=timeout)
    return (r.stdout or "").strip(), (r.stderr or "").strip()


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


print("=== Win32_VideoController ===", flush=True)
out, _ = ps("Get-CimInstance Win32_VideoController | "
            "ForEach-Object { $_.Name + ' || Status=' + "
            "$_.Status + ' || ErrCode=' + "
            "$_.ConfigManagerErrorCode + ' || PNP=' + "
            "$_.PNPDeviceID + ' || Drv=' + $_.DriverVersion }")
print(out, flush=True)

print("\n=== llama-bench --list-devices ===", flush=True)
r = subprocess.run([BENCH, "--list-devices"], capture_output=True,
                   text=True, timeout=120)
print(((r.stdout or "") + (r.stderr or "")).strip(), flush=True)

print("\n=== idle GPU memory, per instance ===", flush=True)
SAMPLE_PS = (
    "$cs = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated "
    "Usage','\\GPU Adapter Memory(*)\\Shared Usage')"
    ".CounterSamples; $cs | ForEach-Object { $_.InstanceName "
    "+ ' | ' + $_.Path.Split(')')[-1] + ' | ' + "
    "[math]::Round($_.CookedValue/1MB,1) }")
for i in (1, 2):
    out, err = ps(SAMPLE_PS, timeout=45)
    print(f"-- sample {i} --", flush=True)
    print(out if out else f"(no output; err={err[:200]})",
          flush=True)
    if i == 1:
        time.sleep(3)

print("\n=== idle aggregate + RAM ===", flush=True)
out, _ = ps("$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
            "Dedicated Usage').CounterSamples | "
            "Measure-Object -Property CookedValue -Sum; "
            "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
            "Shared Usage').CounterSamples | "
            "Measure-Object -Property CookedValue -Sum; "
            "'agg ded {0:N0} MB, agg shr {1:N0} MB' -f "
            "($d.Sum/1MB), ($s.Sum/1MB)", timeout=45)
print(out, flush=True)
out, _ = ps("(Get-CimInstance Win32_OperatingSystem) | "
            "ForEach-Object { 'RAM free {0:N1} GB' -f "
            "($_.FreePhysicalMemory/1MB) }")
print(out, flush=True)
try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)

print("\n=== clock source hunt ===", flush=True)
print("venv python exists:", os.path.isfile(VENV_PY), flush=True)
if os.path.isfile(VENV_PY):
    probe = (
        "import json\n"
        "res = {}\n"
        "try:\n"
        "    import amdsmi\n"
        "    res['import'] = 'ok'\n"
        "    try:\n"
        "        amdsmi.amdsmi_init()\n"
        "        hs = amdsmi.amdsmi_get_processor_handles()\n"
        "        res['handles'] = len(hs)\n"
        "        for i, h in enumerate(hs):\n"
        "            info = {}\n"
        "            try:\n"
        "                info['name'] = str(amdsmi."
        "amdsmi_get_gpu_device_name(h))\n"
        "            except Exception as e:\n"
        "                info['name'] = 'ERR ' + repr(e)\n"
        "            try:\n"
        "                ci = amdsmi.amdsmi_get_clock_info(\n"
        "                    h, amdsmi.AmdSmiClkType.GFX)\n"
        "                info['gfx_clock'] = ci\n"
        "            except Exception as e:\n"
        "                info['gfx_clock'] = 'ERR ' + repr(e)\n"
        "            res[f'dev{i}'] = info\n"
        "        amdsmi.amdsmi_shut_down()\n"
        "    except Exception as e:\n"
        "        res['init'] = 'ERR ' + repr(e)\n"
        "except Exception as e:\n"
        "    res['import'] = 'ERR ' + repr(e)\n"
        "print(json.dumps(res, default=str))\n")
    r = subprocess.run([VENV_PY, "-c", probe],
                       capture_output=True, text=True, timeout=120)
    print("amdsmi probe:", (r.stdout or "").strip()[:1500],
          flush=True)
    if r.returncode != 0:
        print("amdsmi probe stderr:",
              (r.stderr or "").strip()[-500:], flush=True)
for root in (r"C:\Program Files\AMD\ROCm",
             r"C:\Program Files\AMD\CNext"):
    print(f"{root} exists: {os.path.isdir(root)}", flush=True)
    if os.path.isdir(root):
        hits = []
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f.lower() in ("amd-smi.exe", "rocm-smi.exe"):
                    hits.append(os.path.join(dirpath, f))
            if len(hits) > 6:
                break
        print("  smi exes:", hits or "(none)", flush=True)

print("\nT5 RECON DONE", flush=True)
