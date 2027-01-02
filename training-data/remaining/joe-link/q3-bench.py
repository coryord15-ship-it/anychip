# q3-bench.py -- STEP 2b: llama-bench on the Q3 file,
# FULL GPU, fork build (Vulkan backend -- the only bench
# binary on the box; LM Studio's ROCm package ships no
# bench/perplexity tools). Spec command:
#   llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
#               -p 512,4096 -n 128 -d 0,8192 -r 5
# A sampler thread watches Windows GPU counters
# (dedicated + shared) for the whole run: shared usage
# climbing = Windows spilling VRAM into system RAM.
# Guard: LM Studio must be empty. ASCII only.
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FORK = r"D:\YourProject\moe-arm2\fork"
BENCH = os.path.join(FORK, "llama-bench.exe")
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


def ram_free():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | Measure-Object"
             " -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | Measure-Object "
             "-Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=45)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return float(parts[0]), float(parts[1])
    except Exception:
        pass
    return None


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)
print("Q3 exists:", os.path.isfile(Q3), "size:",
      os.path.getsize(Q3) if os.path.isfile(Q3) else "-",
      flush=True)
print("RAM free before (GB):", ram_free(), flush=True)
print("GPU baseline:", gpu_mem(), flush=True)

print("\n=== llama-bench --help (head) ===", flush=True)
try:
    r = subprocess.run([BENCH, "--help"], capture_output=True,
                       text=True, timeout=60, cwd=FORK)
    head = (r.stdout or r.stderr or "").splitlines()[:6]
    for line in head:
        print("  " + line[:200], flush=True)
except Exception as e:
    print("  ERR", repr(e), flush=True)

peak = {"ded": 0.0, "shr": 0.0}
stop = threading.Event()


def sampler():
    while not stop.is_set():
        m = gpu_mem()
        if m:
            peak["ded"] = max(peak["ded"], m[0])
            peak["shr"] = max(peak["shr"], m[1])
        stop.wait(1.0)


args = [BENCH, "-m", Q3, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-p", "512,4096", "-n", "128", "-d", "0,8192",
        "-r", "5"]
print("\n=== BENCH ===", flush=True)
print("cmd:", " ".join(args), flush=True)
th = threading.Thread(target=sampler, daemon=True)
th.start()
t0 = time.time()
try:
    r = subprocess.run(args, capture_output=True, text=True,
                       timeout=3000, cwd=FORK)
    out = (r.stdout or "") + (r.stderr or "")
    print(out, flush=True)
    print("bench rc:", r.returncode, flush=True)
except subprocess.TimeoutExpired:
    print("BENCH TIMED OUT at 3000s", flush=True)
stop.set()
th.join(timeout=10)
print(f"bench wall: {time.time() - t0:.0f}s", flush=True)
print(f"GPU PEAK during bench: dedicated {peak['ded']:.0f} MB,"
      f" shared {peak['shr']:.0f} MB", flush=True)
print("GPU after:", gpu_mem(), flush=True)
print("RAM free after (GB):", ram_free(), flush=True)
print("Q3-BENCH DONE", flush=True)
