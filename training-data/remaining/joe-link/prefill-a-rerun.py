# prefill-a-rerun.py -- STEP 3, Config A rerun CLEAN.
# The first Config A run was VRAM-contaminated (baseline
# dedicated was 14,913 MB -- a leftover allocation from
# the job that ran just before it) and its ub512 bench
# crashed (rc 0xC0000409). This rerun GATES on an idle
# GPU baseline (dedicated < 3000 MB) before loading, and
# re-checks the baseline between invocations.
# Q3_K_XL full GPU, fork llama-bench (Vulkan):
# -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048,
# ub 512/1024/2048, -p 512,4096, -n 0, -r 5.
# ASCII only.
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


def ram_free():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)

print("=== idle-baseline gate (dedicated < 3000 MB) ===",
      flush=True)
ok = False
for i in range(10):
    m = gpu_mem()
    print(f"  sample {i}: {m}", flush=True)
    if m and m[0] < 3000:
        ok = True
        break
    time.sleep(15)
if not ok:
    print("ABORT: GPU never reached idle baseline.", flush=True)
    sys.exit(0)

peak = {"ded": 0.0, "shr": 0.0}
stop = threading.Event()


def sampler():
    while not stop.is_set():
        m = gpu_mem()
        if m:
            peak["ded"] = max(peak["ded"], m[0])
            peak["shr"] = max(peak["shr"], m[1])
        stop.wait(1.0)


th = threading.Thread(target=sampler, daemon=True)
th.start()

for ub in ("512", "1024", "2048"):
    args = [BENCH, "-m", Q3, "-ngl", "99",
            "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0",
            "-b", "2048", "-ub", ub,
            "-p", "512,4096", "-n", "0", "-r", "5"]
    print(f"\n--- ub {ub} ---", flush=True)
    print("cmd:", " ".join(args), flush=True)
    t0 = time.time()
    try:
        r = subprocess.run(args, capture_output=True, text=True,
                           timeout=2400, cwd=FORK)
        out = (r.stdout or "") + (r.stderr or "")
        for line in out.splitlines():
            low = line.lower()
            if ("pp512" in low or "pp4096" in low
                    or "build:" in low or "error" in low):
                print("  " + line[:240], flush=True)
        print(f"rc={r.returncode} wall={time.time() - t0:.0f}s",
              flush=True)
    except subprocess.TimeoutExpired:
        print("TIMEOUT at 2400s", flush=True)
    print(f"GPU peak so far: dedicated {peak['ded']:.0f} MB, "
          f"shared {peak['shr']:.0f} MB", flush=True)
    time.sleep(5)

stop.set()
th.join(timeout=10)
print(f"\nCONFIG A CLEAN PEAK: dedicated {peak['ded']:.0f} MB,"
      f" shared {peak['shr']:.0f} MB", flush=True)
print("GPU after:", gpu_mem(), flush=True)
print("RAM free at end (GB):", ram_free(), flush=True)
print("PREFILL-A-RERUN DONE", flush=True)
