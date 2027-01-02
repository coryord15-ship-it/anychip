# batch1-kv.py -- Batch 1 item 3 (Bob #5): KV cache
# type at real context depths, b12843 llama-bench,
# Q3 full GPU. Arms:
#   (a) -ctk q8_0 -ctv q8_0   (tonight's config)
#   (b) -ctk f16  -ctv f16
#   (c) -ctk f16  -ctv q8_0
# Each (arm, depth) is its own fresh bench process:
# llama-bench -m Q3 -ngl 99 -fa 1 -p 512 -n 128
# -d <0,8192,16384,32768> -r 3 -ctk X -ctv Y.
# Dedicated/shared GPU memory sampled continuously
# during every run; a row whose shared peak climbs
# over the trip line is marked SPILL and never
# averaged. A nonzero exit (OOM) is recorded as
# DOES-NOT-FIT with the output tail.
# Clean-machine gate before every arm. ASCII only.
import json
import os
import re
import subprocess
import sys
import threading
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

ARMS = [("a-q8_0-q8_0", "q8_0", "q8_0"),
        ("b-f16-f16", "f16", "f16"),
        ("c-f16-q8_0", "f16", "q8_0")]
DEPTHS = [0, 8192, 16384, 32768]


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


peak = {"ded": 0.0, "shr": 0.0}
stop_evt = threading.Event()


def sampler():
    while not stop_evt.is_set():
        m = gpu_mem()
        if m:
            peak["ded"] = max(peak["ded"], m[0])
            peak["shr"] = max(peak["shr"], m[1])
        stop_evt.wait(1.5)


results = {}
for arm, ctk, ctv in ARMS:
    print(f"\n########## ARM {arm} ##########", flush=True)
    if not gate_wait(f"kv-{arm}-pre"):
        print(f"  ARM {arm}: GATE NEVER PASSED -- skipped",
              flush=True)
        continue
    for depth in DEPTHS:
        args = [BENCH, "-m", Q3, "-ngl", "99", "-fa", "1",
                "-p", "512", "-n", "128", "-d", str(depth),
                "-r", "3", "-ctk", ctk, "-ctv", ctv]
        print(f"--- arm {arm} depth {depth} ---", flush=True)
        print("cmd:", " ".join(args), flush=True)
        peak["ded"] = 0.0
        peak["shr"] = 0.0
        stop_evt.clear()
        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        t0 = time.time()
        try:
            r = subprocess.run(args, capture_output=True,
                               text=True, timeout=1200, cwd=VK)
            out = (r.stdout or "") + (r.stderr or "")
            rc = r.returncode
        except subprocess.TimeoutExpired:
            out, rc = "", -99
        stop_evt.set()
        th.join(timeout=10)
        tg = parse_tg(out, "tg128")
        pp = parse_tg(out, "pp512")
        spill = peak["shr"] > TRIP_SHARED_MB
        status = "OK"
        if rc != 0 or tg is None:
            status = "FAILED/NO-ROW"
        if spill:
            status += "+SPILL"
        print(f"  rc={rc} tg128={tg} pp512={pp} wall="
              f"{time.time() - t0:.0f}s peak ded="
              f"{peak['ded']:.0f} MB peak shared="
              f"{peak['shr']:.0f} MB -> {status}", flush=True)
        if status.startswith("FAILED"):
            print("  output tail:", flush=True)
            print(out[-1500:], flush=True)
        results[(arm, depth)] = {
            "tg": tg, "pp": pp, "rc": rc,
            "peak_ded": peak["ded"], "peak_shr": peak["shr"],
            "status": status}
        time.sleep(5)

print("\n=== KV TABLE (tg128 tok/s) ===", flush=True)
hdr = "depth  " + "  ".join(f"{a:>16}" for a, _, _ in ARMS)
print(hdr, flush=True)
for depth in DEPTHS:
    cells = []
    for arm, _, _ in ARMS:
        r = results.get((arm, depth))
        if r is None:
            cells.append(f"{'--':>16}")
        elif r["tg"] is None:
            cells.append(f"{'FAIL':>16}")
        else:
            mark = "*" if "SPILL" in r["status"] else ""
            cells.append(f"{r['tg']:>15.2f}{mark}")
    print(f"{depth:<6} " + "  ".join(cells), flush=True)
print("(* = shared-memory spill row, excluded from any "
      "average)", flush=True)
for (arm, depth), r in sorted(results.items()):
    print(f"  {arm} d{depth}: tg={r['tg']} pp={r['pp']} "
          f"rc={r['rc']} peak_ded={r['peak_ded']:.0f} "
          f"peak_shr={r['peak_shr']:.0f} status={r['status']}",
          flush=True)
print("final: LM loaded:", lm_loaded() or "(none)",
      flush=True)
print("final GPU:", gpu_mem(), "RAM free:",
      ram_free_gb(), flush=True)
print("BATCH1-KV DONE", flush=True)
