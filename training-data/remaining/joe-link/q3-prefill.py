# q3-prefill.py -- STEP 3 (Cory's addition): prefill
# measurement on BOTH layouts with the fork llama-bench
# (Vulkan; the only bench binary on the box):
#   A) Q3_K_XL full GPU: -ngl 99
#   B) Q4_K_M Arm B split: -ngl 99 + -ot experts of
#      layers 0-14 on CPU (dense + expert stacks 15-47
#      on GPU, ~13.2 GB budget, as in Arm 2)
# Both: -fa 1 -ctk q8_0 -ctv q8_0 -b 2048, ubatch swept
# 512/1024/2048, -p 512,4096, -n 0 (prefill only), -r 5.
# Continuous GPU counter sampling (dedicated + shared):
# shared climbing = VRAM spill; pp4096 on the split is
# where llama.cpp's bulk CPU->GPU expert copies for
# large batches would show up. ASCII only.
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
Q4 = (r"~\.lmstudio\models\lmstudio-community"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"
OT = (r"blk\.(0|1|2|3|4|5|6|7|8|9|10|11|12|13|14)"
      r"\.ffn_(gate|up|down)_exps\.weight=CPU")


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
print("GPU baseline:", gpu_mem(), flush=True)
print("RAM free before (GB):", ram_free(), flush=True)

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

CONFIGS = [
    ("A Q3_K_XL FULL GPU", Q3, ["-ngl", "99"]),
    ("B Q4_K_M ARM-B SPLIT (-ot layers 0-14 experts CPU)",
     Q4, ["-ngl", "99", "-ot", OT]),
]

for label, model, place in CONFIGS:
    print(f"\n########## CONFIG {label} ##########", flush=True)
    peak["ded"] = 0.0
    peak["shr"] = 0.0
    for ub in ("512", "1024", "2048"):
        args = [BENCH, "-m", model] + place + [
            "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0",
            "-b", "2048", "-ub", ub,
            "-p", "512,4096", "-n", "0", "-r", "5"]
        print(f"\n--- ub {ub} ---", flush=True)
        print("cmd:", " ".join(args), flush=True)
        t0 = time.time()
        try:
            r = subprocess.run(args, capture_output=True,
                               text=True, timeout=2400, cwd=FORK)
            out = (r.stdout or "") + (r.stderr or "")
            # keep the result table + load lines, drop spam
            keep = []
            for line in out.splitlines():
                low = line.lower()
                if ("pp512" in low or "pp4096" in low
                        or "build:" in low or "buffer" in low
                        or "offload" in low or "vulkan" in low
                        and "found" in low or "error" in low
                        or "fail" in low):
                    keep.append(line)
            print("\n".join(keep) if keep else out[-3000:],
                  flush=True)
            print(f"rc={r.returncode} wall="
                  f"{time.time() - t0:.0f}s", flush=True)
        except subprocess.TimeoutExpired:
            print("TIMEOUT at 2400s", flush=True)
        print(f"GPU so far (config {label}): peak dedicated "
              f"{peak['ded']:.0f} MB, peak shared "
              f"{peak['shr']:.0f} MB", flush=True)
    print(f"CONFIG {label} PEAK: dedicated {peak['ded']:.0f} "
          f"MB, shared {peak['shr']:.0f} MB", flush=True)
    print(f"RAM free (GB): {ram_free()}", flush=True)

stop.set()
th.join(timeout=10)
print("\nGPU after all:", gpu_mem(), flush=True)
print("RAM free at end (GB):", ram_free(), flush=True)
print("Q3-PREFILL DONE", flush=True)
