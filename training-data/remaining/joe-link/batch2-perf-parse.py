# batch2-perf-parse.py -- aggregate the Vulkan
# Timings blocks in vk_perf.txt. Block 0 is the
# prompt-eval graph (contains first-use shader
# compilation); the remaining blocks are the 64
# decode graphs. Per-op totals are summed over
# decode blocks only; families are grouped;
# the gap = block Total time - sum(op totals)
# is the inter-op bubble share. Read-only.
# ASCII only.
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RAW = r"D:\YourProject\moe-arm2\vk_perf.txt"

with open(RAW, encoding="utf-8", errors="replace") as f:
    lines = f.read().splitlines()

op_pat = re.compile(
    r"^(.*?):\s*(\d+)\s*x\s*([\d.eE+-]+)\s*us\s*=\s*"
    r"([\d.eE+-]+)\s*us")
tot_pat = re.compile(
    r"^Total time:\s*([\d.eE+-]+)\s*us")

blocks = []
cur = None
for ln in lines:
    s = ln.strip()
    if s.startswith("Vulkan Timings"):
        cur = {"ops": {}, "total": None}
        blocks.append(cur)
        continue
    if cur is None:
        continue
    m = tot_pat.match(s)
    if m:
        cur["total"] = float(m.group(1))
        continue
    m = op_pat.match(s)
    if m:
        name = m.group(1).strip()
        total = float(m.group(4))
        cur["ops"][name] = cur["ops"].get(name, 0.0) + total

print(f"blocks found: {len(blocks)}", flush=True)
dec = [b for b in blocks[1:] if b["total"]]
print(f"decode blocks used: {len(dec)}", flush=True)
if blocks and blocks[0]["total"]:
    print(f"prompt block total: {blocks[0]['total']:.0f} us "
          f"(excluded: prompt eval + shader compile)",
          flush=True)

n = len(dec)
sum_total = sum(b["total"] for b in dec)
agg = {}
for b in dec:
    for k, v in b["ops"].items():
        agg[k] = agg.get(k, 0.0) + v
sum_ops = sum(agg.values())
print(f"decode Total time: sum={sum_total:.0f} us "
      f"per-token={sum_total / n:.1f} us "
      f"-> {1e6 / (sum_total / n):.2f} tok/s", flush=True)
print(f"sum of op totals: {sum_ops:.0f} us "
      f"({sum_ops / sum_total * 100:.1f}% of Total)",
      flush=True)
print(f"gap (Total - ops): {sum_total - sum_ops:.0f} us "
      f"({(sum_total - sum_ops) / sum_total * 100:.1f}%)",
      flush=True)

print("=== top 18 individual ops (decode, per-token) ===",
      flush=True)
for name, tot in sorted(agg.items(),
                        key=lambda kv: -kv[1])[:18]:
    print(f"  {tot / n:9.1f} us/tok  {tot / sum_total * 100:5.1f}%"
          f"  {name[:110]}", flush=True)


def family(name):
    u = name.upper()
    if u.startswith("MUL_MAT_ID"):
        return "expert matmuls (MUL_MAT_ID*)"
    if u.startswith("MUL_MAT"):
        return "dense matmuls (MUL_MAT*)"
    if "FLASH_ATTN" in u:
        return "attention (FLASH_ATTN_EXT)"
    if "TOPK" in u or "SOFT_MAX" in u:
        return "routing/softmax (TOPK/SOFT_MAX)"
    if "RMS_NORM" in u or u.startswith("NORM"):
        return "norms (RMS_NORM*)"
    if "GET_ROWS" in u or "SET_ROWS" in u:
        return "rows/plumbing (GET/SET_ROWS)"
    return "elementwise/other (ADD/GLU/etc)"


fam = {}
for k, v in agg.items():
    fam[family(k)] = fam.get(family(k), 0.0) + v
print("=== families (decode) ===", flush=True)
for name, tot in sorted(fam.items(), key=lambda kv: -kv[1]):
    print(f"  {tot / n:9.1f} us/tok  {tot / sum_total * 100:5.1f}%"
          f"  {name}", flush=True)
print(f"  {(sum_total - sum_ops) / n:9.1f} us/tok  "
      f"{(sum_total - sum_ops) / sum_total * 100:5.1f}%  "
      f"UNACCOUNTED (inter-op gaps)", flush=True)
print("BATCH2-PERF-PARSE DONE", flush=True)
