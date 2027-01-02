# batch2-perf-parse2.py -- corrected aggregation
# of vk_perf.txt. A block counts as a steady-state
# single-token DECODE block only if it contains
# the LM-head op "MUL_MAT_VEC q6_K m=151936 n=1"
# (n=1). Prompt chunks (n>1) and compile-stalled
# early blocks are excluded and counted. Also
# reports the all-blocks aggregate for contrast,
# and Total-minus-ops within decode blocks.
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
head_pat = re.compile(r"MUL_MAT_VEC q6_K m=151936 n=(\d+)")

blocks = []
cur = None
for ln in lines:
    s = ln.strip()
    if s.startswith("Vulkan Timings"):
        cur = {"ops": {}, "total": None, "head_n": None}
        blocks.append(cur)
        continue
    if cur is None:
        continue
    m = tot_pat.match(s)
    if m:
        cur["total"] = float(m.group(1))
        continue
    hm = head_pat.search(s)
    if hm:
        cur["head_n"] = int(hm.group(1))
    m = op_pat.match(s)
    if m:
        name = m.group(1).strip()
        cur["ops"][name] = cur["ops"].get(name, 0.0) \
            + float(m.group(4))

print(f"blocks found: {len(blocks)}", flush=True)
dec = [b for b in blocks if b["head_n"] == 1 and b["total"]]
other = [b for b in blocks if b["head_n"] != 1]
print(f"decode blocks (head n=1): {len(dec)}", flush=True)
print(f"non-decode blocks excluded: {len(other)} "
      f"(head_n values: {[b['head_n'] for b in other]})",
      flush=True)

n = len(dec)
sum_total = sum(b["total"] for b in dec)
agg = {}
for b in dec:
    for k, v in b["ops"].items():
        agg[k] = agg.get(k, 0.0) + v
sum_ops = sum(agg.values())
per = sum_total / n
print(f"decode Total: per-token={per:.1f} us "
      f"-> {1e6 / per:.2f} tok/s", flush=True)
print(f"ops sum per-token: {sum_ops / n:.1f} us "
      f"({sum_ops / sum_total * 100:.1f}% of Total)",
      flush=True)
print(f"Total-minus-ops per-token: "
      f"{(sum_total - sum_ops) / n:.1f} us "
      f"({(sum_total - sum_ops) / sum_total * 100:.1f}%)",
      flush=True)

print("=== top 15 ops (decode blocks, per-token) ===",
      flush=True)
for name, tot in sorted(agg.items(),
                        key=lambda kv: -kv[1])[:15]:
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
print("=== families (decode blocks) ===", flush=True)
for name, tot in sorted(fam.items(), key=lambda kv: -kv[1]):
    print(f"  {tot / n:9.1f} us/tok  {tot / sum_total * 100:5.1f}%"
          f"  {name}", flush=True)

# implied bandwidth of the biggest weight readers
print("=== implied read bandwidth, top weight ops ===",
      flush=True)
for name, tot in sorted(agg.items(),
                        key=lambda kv: -kv[1])[:15]:
    m = re.search(r"m=(\d+) n=(\d+) k=(\d+)", name)
    if not m:
        continue
    mm, nn, kk = (int(m.group(1)), int(m.group(2)),
                  int(m.group(3)))
    if nn != 1:
        continue
    # rough bytes: elements * bits/8 by quant tag
    tag = name.split()[1] if len(name.split()) > 1 else ""
    bits = {"q3_K": 3.4, "q4_K": 4.5, "q5_K": 5.5,
            "q6_K": 6.6, "f32": 32.0}.get(tag, 4.5)
    gb = mm * kk * bits / 8 / 1e9
    us = tot / n
    print(f"  {name[:64]:64} {gb * 1e6 / us:7.0f} GB/s "
          f"({gb:.3f} GB in {us:.1f} us)", flush=True)
print("BATCH2-PERF-PARSE2 DONE", flush=True)
