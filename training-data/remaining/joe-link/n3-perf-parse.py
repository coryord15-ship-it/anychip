# n3-perf-parse.py -- parse vk_perf_fusion_off.txt with the
# exact parser N1 used on vk_perf.txt (blocks start with
# "Vulkan Timings"; op lines "name: N x avg us = total us";
# decode blocks = blocks[2:] with a Total). Read-only.
# ASCII only.
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAW = r"D:\YourProject\moe-arm2\vk_perf_fusion_off.txt"

with open(RAW, encoding="utf-8", errors="replace") as f:
    lines = f.read().splitlines()
print(f"lines: {len(lines)}", flush=True)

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

print(f"blocks: {len(blocks)}", flush=True)
for i, b in enumerate(blocks[:4]):
    print(f"block {i}: {len(b['ops'])} op lines, "
          f"total {b['total']}", flush=True)

dec = [b for b in blocks[2:] if b["total"]]
n = len(dec)
print(f"decode blocks used: {n}", flush=True)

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
print(f"=== FUSION-OFF decode aggregate: {per:.1f} us/token "
      f"-> {1e6 / per:.2f} tok/s (logger timing) ===", flush=True)
tot_count = 0
ranked = sorted(names.items(), key=lambda kv: -kv[1]["tot"])
print("count/token(min-max)  us/token  share  op", flush=True)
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
      f"({sum_ops / sum_total * 100:.2f}% of Total)", flush=True)
print("N3-PERF-PARSE DONE", flush=True)
