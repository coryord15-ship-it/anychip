# batch1-lottery-vk.py -- Batch 1 item 2a (Bob #7):
# spawn lottery / noise floor, Vulkan side.
# 8 FRESH processes of b12843 llama-bench tg128
# (-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128
# -r 3). Each run is a separate process invocation.
# Question: do the 8 means form one tight cluster
# (spread = our noise floor) or two clusters (the
# gfx1201 spawn lottery is real on this box)?
# Clean-machine gate before the arm; GPU counters
# sampled after every run; a run with shared GPU
# memory over the trip line is discarded + rerun.
# ASCII only.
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
TRIP_SHARED_MB = 1500.0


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


def gate(tag):
    ok = True
    loaded = lm_loaded()
    ram = ram_free_gb()
    gpu = gpu_mem()
    print(f"  GATE[{tag}]: LM loaded: "
          f"{loaded if loaded else '(none)'}; RAM free "
          f"{ram:.1f} GB; GPU (ded, shared MB): {gpu}",
          flush=True)
    if loaded or ram <= 8.0 or gpu is None \
            or gpu[1] > 400.0 or gpu[0] > 2500.0:
        ok = False
    print(f"  GATE[{tag}]: {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def gate_wait(tag, tries=4):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(20)
    return False


def parse_tg(out, test):
    """Find the llama-bench row for `test`; return the
    mean t/s (first float in the field after the test
    name)."""
    for line in out.splitlines():
        if "|" not in line:
            continue
        fields = [f.strip() for f in line.split("|")]
        for i, f in enumerate(fields):
            if f == test and i + 1 < len(fields):
                m = re.search(r"\d+\.\d+", fields[i + 1])
                if m:
                    return float(m.group(0))
    return None


ARGS = [BENCH, "-m", Q3, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-p", "512",
        "-n", "128", "-r", "3"]
print("bench cmd:", " ".join(ARGS), flush=True)

if not gate_wait("vk-lottery-pre"):
    print("GATE NEVER PASSED -- arm aborted", flush=True)
    print("BATCH1-LOTTERY-VK DONE", flush=True)
    sys.exit(0)

means = []
for idx in range(1, 9):
    val = None
    for attempt in (1, 2):
        t0 = time.time()
        try:
            r = subprocess.run(ARGS, capture_output=True,
                               text=True, timeout=900, cwd=VK)
            out = (r.stdout or "") + (r.stderr or "")
            rc = r.returncode
        except subprocess.TimeoutExpired:
            out, rc = "", -99
        val = parse_tg(out, "tg128")
        pp = parse_tg(out, "pp512")
        g = gpu_mem()
        print(f"run {idx} attempt {attempt}: rc={rc} "
              f"tg128={val} pp512={pp} wall="
              f"{time.time() - t0:.0f}s GPU after={g}",
              flush=True)
        if idx == 1 and attempt == 1:
            for line in out.splitlines():
                low = line.lower()
                if any(k in low for k in ("vulkan", "radeon",
                                          "device", "ggml")):
                    print("   |", line.rstrip()[:220],
                          flush=True)
        spilled = g is not None and g[1] > TRIP_SHARED_MB
        if val is not None and not spilled:
            break
        print(f"  run {idx} attempt {attempt} DISCARDED "
              f"(val={val}, spilled={spilled}); rerun",
              flush=True)
        val = None
        time.sleep(15)
    means.append(val)
    time.sleep(5)

good = [m for m in means if m is not None]
print("=== 8 fresh-process tg128 means (Vulkan b12843) "
      "===", flush=True)
for i, m in enumerate(means, 1):
    print(f"  run {i}: {m}", flush=True)
if good:
    lo, hi = min(good), max(good)
    avg = sum(good) / len(good)
    print(f"  n={len(good)} min={lo:.2f} max={hi:.2f} "
          f"mean={avg:.2f} spread={hi - lo:.2f} "
          f"({(hi - lo) / avg * 100:.1f}% of mean)",
          flush=True)
print("final GPU:", gpu_mem(), "RAM free:",
      ram_free_gb(), flush=True)
print("BATCH1-LOTTERY-VK DONE", flush=True)
