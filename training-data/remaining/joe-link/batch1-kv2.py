# batch1-kv2.py -- Batch 1 item 3 fix-up: rerun the
# depth rows of batch1-kv with corrected row parsing
# (llama-bench names depth rows "tg128 @ d16384", and
# batch1-kv's parser required an exact "tg128" field,
# so depth values came back None; every run itself
# was rc=0). Same commands, same gate, same sampler.
# Prints the raw bench rows verbatim. ASCII only.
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
DEPTHS = [8192, 16384, 32768]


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
    loaded = lm_loaded()
    ram = ram_free_gb()
    gpu = gpu_mem()
    ok = not loaded and ram > 8.0 and gpu is not None \
        and gpu[1] <= 400.0 and gpu[0] <= 2500.0
    print(f"  GATE[{tag}]: LM={loaded or '(none)'} RAM="
          f"{ram:.1f} GPU={gpu} -> "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def gate_wait(tag, tries=4):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(20)
    return False


def parse_row(out, prefix):
    """Row whose test field starts with prefix, e.
    'tg128' or 'tg128 @ d16384'. Returns mean float."""
    for line in out.splitlines():
        if "|" not in line:
            continue
        fields = [f.strip() for f in line.split("|")]
        for i, f in enumerate(fields):
            if f.startswith(prefix) and i + 1 < len(fields):
                m = re.search(r"\d+\.\d+", fields[i + 1])
                if m:
                    return float(m.group(0)), line.strip()
    return None, None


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
    if not gate_wait(f"kv2-{arm}-pre"):
        print(f"  ARM {arm}: GATE NEVER PASSED", flush=True)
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
        tg, tgline = parse_row(out, "tg128")
        pp, ppline = parse_row(out, "pp512")
        spill = peak["shr"] > TRIP_SHARED_MB
        print(f"  rc={rc} tg128={tg} pp512={pp} wall="
              f"{time.time() - t0:.0f}s peak_ded="
              f"{peak['ded']:.0f} peak_shr={peak['shr']:.0f}"
              f" spill={spill}", flush=True)
        if tgline:
            print("  RAW:", tgline[:240], flush=True)
        if ppline:
            print("  RAW:", ppline[:240], flush=True)
        results[(arm, depth)] = (tg, pp, rc, peak["ded"],
                                 peak["shr"], spill)
        time.sleep(5)

print("\n=== KV DEPTH TABLE (tg128 tok/s) ===", flush=True)
for depth in DEPTHS:
    cells = []
    for arm, _, _ in ARMS:
        r = results.get((arm, depth))
        if r is None or r[0] is None:
            cells.append(f"{arm}=FAIL")
        else:
            mark = "*" if r[5] else ""
            cells.append(f"{arm}={r[0]:.2f}{mark}")
    print(f"  d{depth}: " + "  ".join(cells), flush=True)
print("final GPU:", gpu_mem(), "RAM free:",
      ram_free_gb(), "LM:", lm_loaded() or "(none)",
      flush=True)
print("BATCH1-KV2 DONE", flush=True)
