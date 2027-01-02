# t2-unpinned-id.py -- close Bob's T2 question
# with direct evidence: one UNPINNED bench run
# (-r 1) printing the JSON rows' devices /
# gpu_info / main_gpu fields, plus machine-state
# context for today's prefill wobble (RAM
# configured clock = EXPO check, active power
# plan). Gate first. ASCII only.
import json
import os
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


def ps(cmd, timeout=60):
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        cmd], capture_output=True, text=True,
                       timeout=timeout)
    return ((r.stdout or "") + (r.stderr or "")).strip()


def ram_free_gb():
    out = ps("(Get-CimInstance Win32_OperatingSystem) | "
             "ForEach-Object { '{0:N1}' -f "
             "($_.FreePhysicalMemory/1MB) }")
    try:
        return float(out.splitlines()[-1].replace(",", ""))
    except Exception:
        return -1.0


def llama_procs():
    r = subprocess.run(["tasklist"], capture_output=True,
                       text=True, timeout=60)
    low = (r.stdout or "").lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in low]


loaded = lm_loaded()
ram = ram_free_gb()
procs = llama_procs()
print(f"GATE: LM {loaded}; RAM {ram:.1f} GB; procs "
      f"{procs or '(none)'}", flush=True)
if loaded == [] and ram > 8.0 and not procs:
    cmd = [BENCH, "-m", Q3, "-ngl", "99", "-fa", "1",
           "-ctk", "q8_0", "-ctv", "q8_0", "-p", "4096",
           "-n", "128", "-r", "1", "-o", "json"]
    print("RUN unpinned:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=600)
    out = r.stdout or ""
    rows = json.loads(out[out.index("["):])
    for row in rows:
        print("ROW: devices=", row.get("devices"),
              "| gpu_info=", row.get("gpu_info"),
              "| main_gpu=", row.get("main_gpu"),
              "| split_mode=", row.get("split_mode"),
              "| n_prompt=", row.get("n_prompt"),
              "| n_gen=", row.get("n_gen"),
              "| avg_ts=", row.get("avg_ts"), flush=True)
else:
    print("GATE FAILED -- run skipped", flush=True)

print("\n=== RAM config (EXPO check) ===", flush=True)
print(ps("Get-CimInstance Win32_PhysicalMemory | "
         "ForEach-Object { $_.DeviceLocator + "
         "' | Speed ' + $_.Speed + "
         "' | ConfiguredClockSpeed ' + "
         "$_.ConfiguredClockSpeed + ' | CapacityGB ' + "
         "[math]::Round($_.Capacity/1GB,0) }"), flush=True)
print("\n=== active power plan ===", flush=True)
print(ps("powercfg /getactivescheme"), flush=True)
print("llama procs:", llama_procs() or "(none)", flush=True)
print("T2 UNPINNED ID DONE", flush=True)
