# batch2-perf.py -- Batch 2 arm 3 (Bob #28):
# per-op decode profile of the Q3 on Vulkan
# b12843 with GGML_VK_PERF_LOGGER=1. Generate 64
# tokens from a short prompt via llama-cli, save
# the raw log, parse op timings on the PC, print
# a ranked summary. Profiling only -- no fixing.
# Gate before the run. ASCII only.
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
CLI = os.path.join(VK, "llama-cli.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"
RAW = r"D:\YourProject\moe-arm2\vk_perf.txt"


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
    try:
        loaded = lm_loaded()
    except Exception as e:
        loaded = f"ERR {e!r}"
    ram = ram_free_gb()
    gpu = gpu_mem()
    print(f"  GATE[{tag}]: LM loaded: {loaded}; RAM free "
          f"{ram:.1f} GB; GPU (ded, shared MB): {gpu}",
          flush=True)
    if loaded or ram <= 8.0 or gpu is None \
            or gpu[1] > 400.0 or gpu[0] > 2500.0:
        ok = False
    print(f"  GATE[{tag}]: {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


if not gate("perf-pre"):
    time.sleep(30)
    if not gate("perf-pre#2"):
        print("GATE NEVER PASSED -- arm aborted", flush=True)
        print("BATCH2-PERF DONE", flush=True)
        sys.exit(0)

env = dict(os.environ)
env["GGML_VK_PERF_LOGGER"] = "1"
args = [CLI, "-m", Q3, "-ngl", "99", "-fa", "1",
        "-t", "12", "-p", "write a quicksort in C",
        "-n", "64", "--no-warmup"]
print("cli cmd:", " ".join(args), flush=True)
print("env: GGML_VK_PERF_LOGGER=1", flush=True)
t0 = time.time()
try:
    r = subprocess.run(args, input="", capture_output=True,
                       text=True, timeout=1200, cwd=VK,
                       env=env)
    out = (r.stdout or "") + "\n--- STDERR ---\n" \
        + (r.stderr or "")
    rc = r.returncode
except subprocess.TimeoutExpired:
    out, rc = "", -99
print(f"rc={rc} wall={time.time() - t0:.0f}s "
      f"out_chars={len(out)}", flush=True)
with open(RAW, "w", encoding="utf-8", errors="replace") as f:
    f.write(out)
print("raw log saved to", RAW, flush=True)
print("GPU after:", gpu_mem(), flush=True)

lines = out.splitlines()
print(f"total output lines: {len(lines)}", flush=True)

# llama_perf summary lines (ground truth for rates)
for ln in lines:
    if "llama_perf" in ln or "eval time" in ln \
            or "prompt eval" in ln:
        print("  perf|", ln.rstrip()[:220], flush=True)

# tolerant op-timing parse: aggregate any
# "name: NNN us" / "name NNN.NN ms" style entries
# (normalize any micro-sign chars to plain "u")
for _ch in (chr(0xB5), chr(0x3BC)):
    out = out.replace(_ch, "u")
agg = {}
pat = re.compile(
    r"([A-Za-z][A-Za-z0-9_.\-/ ]{1,60}?)[\s:=]+"
    r"(\d+(?:\.\d+)?)\s*(us|ms)\b")
for ln in lines:
    for m in pat.finditer(ln):
        name = m.group(1).strip()
        val = float(m.group(2))
        if m.group(3) == "ms":
            val *= 1000.0
        if len(name) < 2 or name.lower().startswith("http"):
            continue
        cnt, tot = agg.get(name, (0, 0.0))
        agg[name] = (cnt + 1, tot + val)
if agg:
    print("=== parsed op timings (aggregated) ===",
          flush=True)
    ranked = sorted(agg.items(),
                    key=lambda kv: -kv[1][1])
    grand = sum(v[1] for v in agg.values())
    print(f"grand total parsed: {grand:.0f} us over "
          f"{len(agg)} distinct names", flush=True)
    for name, (cnt, tot) in ranked[:25]:
        print(f"  {tot:12.0f} us  x{cnt:<5} {name}",
              flush=True)
else:
    print("no op-timing pattern matched", flush=True)

# whatever the logger emitted, show its own lines
perf_lines = [ln for ln in lines
              if "perf" in ln.lower()
              or "ggml_vulkan" in ln.lower()]
print(f"=== perf/vulkan lines: {len(perf_lines)} "
      "(first 40 + last 40) ===", flush=True)
for ln in perf_lines[:40]:
    print("  raw|", ln.rstrip()[:220], flush=True)
if len(perf_lines) > 40:
    print("  ... (middle elided) ...", flush=True)
    for ln in perf_lines[-40:]:
        print("  raw|", ln.rstrip()[:220], flush=True)
print("BATCH2-PERF DONE", flush=True)
