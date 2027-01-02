# fmt-bench.py -- Bob #23 format shootout, step 2:
# clean-machine gate, then official Vulkan b12843
# llama-bench on UD-IQ3_XXS, identical protocol to the
# Q3_K_XL record: -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
# -p 512,4096 -n 128 -d 0,8192 -r 5. GPU dedicated/
# shared counters sampled throughout; peaks reported.
# ASCII only.
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORK = r"D:\YourProject\moe-arm2"
B12843 = os.path.join(WORK, "vulkan-official", "b12843")
BENCH = os.path.join(B12843, "llama-bench.exe")
MODEL = os.path.join(WORK, "formats",
                     "Qwen3-Coder-30B-A3B-Instruct-"
                     "UD-IQ3_XXS.gguf")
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


def ram_free_gb():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { $_.FreePhysicalMemory/1MB }"],
        capture_output=True, text=True, timeout=60)
    try:
        return float((r.stdout or "0").strip())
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


def llama_procs():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-Process | Where-Object { $_.ProcessName "
         "-like 'llama*' } | Measure-Object).Count"],
        capture_output=True, text=True, timeout=60)
    try:
        return int((r.stdout or "0").strip())
    except ValueError:
        return -1


print("=== gate ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)", flush=True)
ram = ram_free_gb()
print(f"RAM free: {ram:.1f} GB", flush=True)
nprocs = llama_procs()
print("llama processes running:", nprocs, flush=True)
base = gpu_mem()
print("GPU idle baseline (ded MB, shared MB):", base,
      flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)
if ram < 8:
    print("ABORT: RAM free < 8 GB.", flush=True)
    sys.exit(0)
if nprocs not in (0,):
    print("ABORT: llama processes already running.",
          flush=True)
    sys.exit(0)
if not os.path.isfile(MODEL):
    print("ABORT: model file missing:", MODEL, flush=True)
    sys.exit(0)
print("model size:", os.path.getsize(MODEL), flush=True)

r = subprocess.run([BENCH, "--list-devices"],
                   capture_output=True, text=True, timeout=120,
                   cwd=B12843)
print("--- list-devices ---", flush=True)
print(((r.stdout or "") + (r.stderr or "")).strip()[:600],
      flush=True)

peaks = {"ded": 0.0, "shr": 0.0}
stop = threading.Event()


def sampler():
    while not stop.is_set():
        m = gpu_mem()
        if m:
            peaks["ded"] = max(peaks["ded"], m[0])
            peaks["shr"] = max(peaks["shr"], m[1])
        stop.wait(3)


args = [BENCH, "-m", MODEL, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-p", "512,4096", "-n", "128",
        "-d", "0,8192", "-r", "5"]
print("\n=== bench ===", flush=True)
print("cmd:", " ".join(args), flush=True)
t = threading.Thread(target=sampler, daemon=True)
t.start()
t0 = time.time()
try:
    r = subprocess.run(args, capture_output=True, text=True,
                       timeout=2400, cwd=B12843)
    out = (r.stdout or "") + (r.stderr or "")
    print(out[-9000:], flush=True)
    print(f"bench rc={r.returncode} "
          f"wall={time.time() - t0:.0f}s", flush=True)
except subprocess.TimeoutExpired:
    print("BENCH TIMEOUT at 2400s", flush=True)
stop.set()
t.join(timeout=10)
print(f"PEAK dedicated MB: {peaks['ded']:.0f}", flush=True)
print(f"PEAK shared MB: {peaks['shr']:.0f}", flush=True)
time.sleep(5)
print("GPU after:", gpu_mem(), flush=True)
print(f"RAM free after: {ram_free_gb():.1f} GB", flush=True)
print("llama processes after:", llama_procs(), flush=True)
print("FMT-BENCH DONE", flush=True)
