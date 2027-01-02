# batch2-perf-parse3.py -- final aggregation of
# vk_perf.txt using the measured block structure:
# blocks 0-1 = prompt eval (27 op lines, shader
# compilation inside), blocks 2..64 = 63 steady
# single-token decode graphs (23 op lines each,
# flash q n=1). Aggregate decode blocks only.
# Note: in every block, sum(op totals) == the
# block "Total time" -- the logger's Total is its
# own op sum, so inter-op gaps are not visible
# in this accounting (reported as such).
# Read-only. ASCII only.
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RAW = r"D:\YourProject\moe-arm2\vk_perf.txt"

with open(RAW, encoding="utf-8", errors="replace") as f:
    lines = f.read().splitlines()

op_pat = re.compile(
    r"^(.*?):\s*(\d+)\s*x\s*([\d.eE+-]+)\s*us\s*=\s*"
    r"([\d.eE+-]+)\s*us")
tot_pat = re.compile(r"^Total time:\s*([\d.eE+-]+)\s*us")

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
        cur["ops"][name] = cur["ops"].get(name, 0.0) \
            + float(m.group(4))

dec = [b for b in blocks[2:] if b["total"]]
n = len(dec)
sum_total = sum(b["total"] for b in dec)
agg = {}
for b in dec:
    for k, v in b["ops"].items():
        agg[k] = agg.get(k, 0.0) + v
sum_ops = sum(agg.values())
per = sum_total / n
print(f"decode blocks: {n}; per-token Total "
      f"{per:.1f} us -> {1e6 / per:.2f} tok/s", flush=True)
print(f"ops sum per-token: {sum_ops / n:.1f} us "
      f"({sum_ops / sum_total * 100:.2f}% of Total); "
      f"residual {(sum_total - sum_ops) / n:.2f} us",
      flush=True)

print("=== top 15 ops (decode, per-token) ===", flush=True)
ranked = sorted(agg.items(), key=lambda kv: -kv[1])
for name, tot in ranked[:15]:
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

print("=== implied read bandwidth (top ops) ===",
      flush=True)
BITS = {"q3_K": 3.4, "q4_K": 4.5, "q5_K": 5.5,
        "q6_K": 6.6, "f32": 32.0, "f16": 16.0}
for name, tot in ranked[:15]:
    m = re.search(r"m=(\d+) n=(\d+) k=(\d+)", name)
    if not m:
        continue
    mm, nn, kk = (int(m.group(1)), int(m.group(2)),
                  int(m.group(3)))
    toks = name.split()
    tag = ""
    for t in toks:
        if t in BITS:
            tag = t
            break
    if not tag:
        continue
    mult = nn if name.upper().startswith("MUL_MAT_ID") \
        else 1
    if not name.upper().startswith("MUL_MAT_ID") and nn != 1:
        continue
    gb = mm * kk * BITS[tag] / 8 / 1e9 * mult
    us = tot / n
    print(f"  {name[:58]:58} {gb * 1e6 / us:6.0f} GB/s "
          f"({gb:.3f} GB / {us:.1f} us)", flush=True)
print("BATCH2-PERF-PARSE3 DONE", flush=True)
