# n3-perf.py -- N3 follow-up: perf-logger run with fusion OFF,
# mirroring batch2-perf.py exactly (llama-cli, same prompt,
# GGML_VK_PERF_LOGGER=1) plus GGML_VK_DISABLE_FUSION=1, so the
# per-op table is directly comparable to the fusion-ON profile
# in vk_perf.txt (N1). Raw log saved to a NEW file --
# vk_perf.txt is NOT overwritten. Gate before the run.
# ASCII only.
import os
import re
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
CLI = os.path.join(VK, "llama-cli.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
RAW = r"D:\YourProject\moe-arm2\vk_perf_fusion_off.txt"


def ps(cmd, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout


def gpu_mem():
    out = ps("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "Write-Output ([math]::Round($d.Sum/1MB,1));"
             "Write-Output ([math]::Round($s.Sum/1MB,1))")
    lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
    return float(lines[0]), float(lines[1])


def free_ram_gb():
    out = ps("$o=Get-CimInstance Win32_OperatingSystem;"
             "Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))")
    return float(out.strip().splitlines()[-1])


def llama_procs():
    out = subprocess.run(["tasklist"], capture_output=True, text=True,
                         timeout=60).stdout.lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in out]


def gate(tag):
    try:
        ram = free_ram_gb()
        ded, shr = gpu_mem()
        procs = llama_procs()
    except Exception as e:
        print(f"GATE {tag}: ERROR {e}", flush=True)
        return False
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
    print(f"GATE {tag}: {'PASS' if ok else 'FAIL'} "
          f"ram={ram} ded={ded} shr={shr} procs={procs}", flush=True)
    return ok


ok = gate("n3perf-pre")
if not ok:
    time.sleep(30)
    ok = gate("n3perf-pre#2")
if not ok:
    print("GATE NEVER PASSED -- perf arm aborted", flush=True)
    print("N3-PERF DONE", flush=True)
    sys.exit(0)

env = dict(os.environ)
for k in list(env):
    if k.startswith("GGML_VK") or k.startswith("GGML_CUDA"):
        del env[k]
env["GGML_VK_PERF_LOGGER"] = "1"
env["GGML_VK_DISABLE_FUSION"] = "1"
args = [CLI, "-m", Q3, "-ngl", "99", "-fa", "1",
        "-t", "12", "-p", "write a quicksort in C",
        "-n", "64", "--no-warmup"]
print("cli cmd:", " ".join(args), flush=True)
print("env: GGML_VK_PERF_LOGGER=1 GGML_VK_DISABLE_FUSION=1",
      flush=True)
t0 = time.time()
try:
    r = subprocess.run(args, input="", capture_output=True,
                       text=True, timeout=1200, cwd=VK, env=env)
    out = (r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or "")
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

for ln in lines:
    if "llama_perf" in ln or "eval time" in ln \
            or "prompt eval" in ln:
        print("  perf|", ln.rstrip()[:220], flush=True)

for _ch in (chr(0xB5), chr(0x3BC)):
    out = out.replace(_ch, "u")
lines = out.splitlines()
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
    print("=== parsed op timings (aggregated) ===", flush=True)
    ranked = sorted(agg.items(), key=lambda kv: -kv[1][1])
    grand = sum(v[1] for v in agg.values())
    print(f"grand total parsed: {grand:.0f} us over "
          f"{len(agg)} distinct names", flush=True)
    for name, (cnt, tot) in ranked[:25]:
        print(f"  {tot:12.0f} us  x{cnt:<5} {name}", flush=True)
else:
    print("no op-timing pattern matched", flush=True)

perf_lines = [ln for ln in lines
              if "perf" in ln.lower() or "ggml_vulkan" in ln.lower()]
print(f"=== perf/vulkan lines: {len(perf_lines)} "
      "(first 40 + last 40) ===", flush=True)
for ln in perf_lines[:40]:
    print("  raw|", ln.rstrip()[:220], flush=True)
if len(perf_lines) > 40:
    print("  ... (middle elided) ...", flush=True)
    for ln in perf_lines[-40:]:
        print("  raw|", ln.rstrip()[:220], flush=True)

ok = gate("n3perf-final")
print("N3-PERF DONE", flush=True)
