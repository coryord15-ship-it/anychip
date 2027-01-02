# n1-recheck.py -- Bob test N1: raw-log recheck, no GPU.
# 1) Dump head of vk_perf.txt + search it for device lines.
# 2) Parse ALL blocks: per op line keep the COUNT column;
#    print one full decode block verbatim; aggregate the
#    decode blocks (count/token, us/token, share).
# 3) Capture the raw ggml_vulkan device line from the
#    b12843 binaries (--list-devices, no model load) and
#    vulkaninfo driver lines if vulkaninfo exists.
# Read-only. ASCII only.
import os
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAW = r"D:\YourProject\moe-arm2\vk_perf.txt"
B12843 = r"D:\YourProject\moe-arm2\vulkan-official\b12843"

print("=== vk_perf.txt basics ===", flush=True)
size = os.path.getsize(RAW)
with open(RAW, encoding="utf-8", errors="replace") as f:
    lines = f.read().splitlines()
print(f"size {size} bytes, {len(lines)} lines", flush=True)

print("--- first 40 lines verbatim ---", flush=True)
for ln in lines[:40]:
    print("H| " + ln, flush=True)

print("--- lines mentioning ggml_vulkan / RADV / warp / "
      "device (whole file) ---", flush=True)
hits = 0
for i, ln in enumerate(lines):
    low = ln.lower()
    if ("ggml_vulkan" in low or "radv" in low
            or "warp" in low):
        print(f"D[{i}]| " + ln, flush=True)
        hits += 1
        if hits > 20:
            break
if hits == 0:
    print("(none in vk_perf.txt)", flush=True)

op_pat = re.compile(
    r"^(.*?):\s*(\d+)\s*x\s*([\d.eE+-]+)\s*us\s*=\s*"
    r"([\d.eE+-]+)\s*us")
tot_pat = re.compile(r"^Total time:\s*([\d.eE+-]+)\s*us")

blocks = []
cur = None
for ln in lines:
    s = ln.strip()
    if s.startswith("Vulkan Timings"):
        cur = {"ops": {}, "total": None, "raw": []}
        blocks.append(cur)
        continue
    if cur is None:
        continue
    cur["raw"].append(ln)
    m = tot_pat.match(s)
    if m:
        cur["total"] = float(m.group(1))
        continue
    m = op_pat.match(s)
    if m:
        name = m.group(1).strip()
        cnt = int(m.group(2))
        tot = float(m.group(4))
        e = cur["ops"].setdefault(name, [0, 0.0])
        e[0] += cnt
        e[1] += tot

print(f"\n=== blocks: {len(blocks)} ===", flush=True)
for i, b in enumerate(blocks[:4]):
    print(f"block {i}: {len(b['ops'])} op lines, "
          f"total {b['total']}", flush=True)

dec = [b for b in blocks[2:] if b["total"]]
n = len(dec)
print(f"decode blocks used: {n}", flush=True)

print("--- first decode block (index 2) verbatim ---",
      flush=True)
for ln in blocks[2]["raw"]:
    print("B| " + ln, flush=True)

# count constancy across decode blocks
names = {}
for b in dec:
    for name, (cnt, tot) in b["ops"].items():
        e = names.setdefault(
            name, {"cmin": cnt, "cmax": cnt, "tot": 0.0})
        e["cmin"] = min(e["cmin"], cnt)
        e["cmax"] = max(e["cmax"], cnt)
        e["tot"] += tot
sum_total = sum(b["total"] for b in dec)
per = sum_total / n
print(f"\n=== decode aggregate: {per:.1f} us/token "
      f"-> {1e6 / per:.2f} tok/s ===", flush=True)
tot_count = 0
ranked = sorted(names.items(), key=lambda kv: -kv[1]["tot"])
print("count/token(min-max)  us/token  share  op",
      flush=True)
for name, e in ranked:
    us = e["tot"] / n
    tot_count += e["cmin"]
    print(f"{e['cmin']:>5}-{e['cmax']:<5} {us:9.1f} "
          f"{e['tot'] / sum_total * 100:5.1f}%  "
          f"{name[:120]}", flush=True)
print(f"SUM of counts (min) per token = {tot_count}",
      flush=True)
sum_ops = sum(e["tot"] for e in names.values())
print(f"ops sum/token {sum_ops / n:.1f} us "
      f"({sum_ops / sum_total * 100:.2f}% of Total)",
      flush=True)

print("\n=== prompt blocks (0-1) counts ===", flush=True)
for i in (0, 1):
    if i < len(blocks):
        c = sum(v[0] for v in blocks[i]["ops"].values())
        print(f"block {i}: {len(blocks[i]['ops'])} lines, "
              f"count sum {c}, total {blocks[i]['total']}",
              flush=True)


def run(cmd, cwd=None, timeout=90):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True,
                           text=True, errors="replace",
                           timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"<failed: {e}>"


print("\n=== device line: llama-cli --list-devices ===",
      flush=True)
out = run([os.path.join(B12843, "llama-cli.exe"),
           "--list-devices"], cwd=B12843)
print(out[:4000], flush=True)
if "ggml_vulkan" not in out:
    print("=== device line: llama-bench --list-devices "
          "===", flush=True)
    out2 = run([os.path.join(B12843, "llama-bench.exe"),
                "--list-devices"], cwd=B12843)
    print(out2[:4000], flush=True)

print("\n=== vulkaninfo ===", flush=True)
w = run(["where", "vulkaninfo"], timeout=30)
print("where vulkaninfo:", w.strip()[:500], flush=True)
if "vulkaninfo" in w.lower() and "INFO:" not in w:
    full = run(["vulkaninfo"], timeout=120)
    keep = []
    for ln in full.splitlines():
        low = ln.lower()
        if ("drivername" in low or "driverinfo" in low
                or "devicename" in low
                or "driverversion" in low
                or "apiversion" in low
                or "vendorid" in low):
            keep.append(ln.rstrip())
    print(f"vulkaninfo total lines: "
          f"{len(full.splitlines())}; matched:", flush=True)
    for ln in keep[:40]:
        print("V| " + ln, flush=True)
    if not keep:
        print("(no driver/device lines matched; first 30 "
              "lines:)", flush=True)
        for ln in full.splitlines()[:30]:
            print("V| " + ln, flush=True)

print("N1-RECHECK DONE", flush=True)
