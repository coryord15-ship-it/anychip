# lm-anomaly-final.py -- LM anomaly hunt, closing job.
# 1) Fill the one empty cell in the table: hosted
#    decode on the standard battery prompt (300 tok,
#    shallow) with the config AS FOUND (FA off) --
#    every other arm's battery decode is FA-on or
#    Vulkan; the baseline was only measured after
#    the deep prompt.
# 2) Final state verification: runtime selection,
#    Q3 config bytes vs the known original, LM empty,
#    GPU/RAM baseline, no stray llama-server procs
#    beyond LM's own (none while unloaded).
# LM relaunched normally at the end. ASCII only.
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
LMS_EXE = r"C:\Program Files\LM Studio\LM Studio.exe"
LM = "http://127.0.0.1:1298"
LOGDIR = os.path.join(USER, ".lmstudio", "server-logs",
                      "2026-11")
DETACHED = 0x00000008 | 0x00000200
MID = "unsloth/qwen3-coder-30b-a3b-instruct"
CFG = os.path.join(
    USER, ".lmstudio", ".internal",
    "user-concrete-model-default-config", "unsloth",
    "Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf.json")
BATTERY = ("Write a Python function that implements a "
           "binary search tree with insert, delete, and "
           "in-order traversal. Include docstrings and "
           "example usage.")
EXPECTED_FIELDS = {
    "llm.load.contextLength": 16384,
    "llm.load.llama.cpuThreadPoolSize": 12,
    "llm.load.llama.acceleration.offloadRatio": 1.0,
    "llm.load.numParallelSessions": 1,
    "llm.load.llama.keepModelInMemory": False,
}


def http(base, path, payload=None, timeout=30):
    url = base + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def lm_up():
    try:
        http(LM, "/v1/models", timeout=5)
        return True
    except Exception:
        return False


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

    walk(http(LM, "/api/v0/models"))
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


def log_snapshot():
    snap = {}
    for p in glob.glob(os.path.join(LOGDIR, "*.log")):
        try:
            snap[p] = os.path.getsize(p)
        except OSError:
            pass
    return snap


def log_delta(snap):
    out = []
    for p in sorted(glob.glob(os.path.join(LOGDIR, "*.log"))):
        off = snap.get(p, 0)
        try:
            with open(p, "r", errors="replace") as f:
                f.seek(off)
                out.append(f.read())
        except OSError:
            pass
    return "\n".join(out)


def kill_lm():
    for image in ("LM Studio.exe", "llama-server.exe"):
        subprocess.run(["taskkill", "/F", "/T", "/IM", image],
                       capture_output=True, text=True,
                       timeout=30)
    for i in range(12):
        if not lm_up():
            break
        time.sleep(5)
    time.sleep(4)
    print("  API up after kill:", lm_up(), flush=True)


def launch_lm():
    p = subprocess.Popen([LMS_EXE, "--run-as-service"],
                         creationflags=DETACHED,
                         close_fds=True)
    print(f"  launched LM Studio pid {p.pid}", flush=True)
    for i in range(36):
        if lm_up():
            print(f"  API up after ~{(i + 1) * 5}s",
                  flush=True)
            return True
        time.sleep(5)
    print("  API never came up", flush=True)
    return False


print("=== config check (must be as found) ===",
      flush=True)
with open(CFG, errors="replace") as f:
    cfg = json.load(f)
got = {fld["key"]: fld["value"]
       for fld in cfg.get("load", {}).get("fields", [])}
print("config fields:", got, flush=True)
print("matches expected original:",
      got == EXPECTED_FIELDS, flush=True)

res = {}
print("\n=== baseline battery decode (config as "
      "found) ===", flush=True)
if not lm_up():
    launch_lm()
loaded = lm_loaded()
print("loaded at start:", loaded or "(none)", flush=True)
gpu = gpu_mem()
ram = ram_free_gb()
print(f"gate: GPU {gpu} RAM {ram:.1f}", flush=True)
if not loaded and ram > 8.0 and gpu and gpu[1] <= 400.0:
    snap = log_snapshot()
    try:
        http(LM, "/v1/chat/completions",
             {"model": MID,
              "messages": [{"role": "user",
                            "content": "Say OK."}],
              "max_tokens": 4, "temperature": 0},
             timeout=1200)
        print("  JIT load OK", flush=True)
        r = http(LM, "/v1/chat/completions",
                 {"model": MID,
                  "messages": [{"role": "user",
                                "content": BATTERY}],
                  "max_tokens": 300, "temperature": 0},
                 timeout=1200)
        print(f"  battery usage={r.get('usage', {})}",
              flush=True)
        time.sleep(3)
        delta = log_delta(snap)
        ev = re.findall(
            r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*"
            r"(\d+) tokens \(.*?([\d.]+) tokens per "
            r"second\)", delta)
        print("  eval lines:", ev, flush=True)
        for ms, n, rate in ev:
            if int(n) >= 250:
                res["battery_decode_tok_s"] = float(rate)
                res["battery_decode_tokens"] = int(n)
        print("  battery decode (baseline, FA off):",
              res, flush=True)
    except Exception as e:
        print("  FAILED:", e, flush=True)
else:
    print("  gate not clean -- skipped", flush=True)

print("\n=== restore + final verification ===",
      flush=True)
kill_lm()
launch_lm()
try:
    print("LM loaded (must be none):",
          lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", e, flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-CimInstance Win32_Process | Where-Object { "
     "$_.Name -eq 'llama-server.exe' } | ForEach-Object "
     "{ $_.ProcessId }"],
    capture_output=True, text=True, timeout=60)
print("llama-server processes (must be none):",
      (r.stdout or "").strip() or "(none)", flush=True)
print("GPU final:", gpu_mem(), "RAM free:",
      ram_free_gb(), flush=True)
print("SUMMARY battery-baseline:", res, flush=True)
print("LM-ANOMALY-FINAL DONE", flush=True)
