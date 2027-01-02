# batch2-perf-blocks.py -- dump the per-block
# structure of vk_perf.txt: for each Vulkan
# Timings block print index, Total us, the
# LM-head op line verbatim, the FLASH_ATTN q
# shape, MUL_MAT_ID batch values present, op
# line count, and sum of op totals. Read-only.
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
tot_pat = re.compile(r"^Total time:\s*([\d.eE+-]+)\s*us")

blocks = []
cur = None
for ln in lines:
    s = ln.strip()
    if s.startswith("Vulkan Timings"):
        cur = {"total": None, "head": None, "flash": [],
               "idbatch": set(), "nops": 0, "opsum": 0.0}
        blocks.append(cur)
        continue
    if cur is None:
        continue
    m = tot_pat.match(s)
    if m:
        cur["total"] = float(m.group(1))
        continue
    if s.startswith("MUL_MAT_VEC q6_K m=151936"):
        cur["head"] = s[:80]
    if s.startswith("FLASH_ATTN_EXT"):
        fm = re.search(r"q\(128,(\d+),", s)
        if fm:
            cur["flash"].append(int(fm.group(1)))
    if s.startswith("MUL_MAT_ID "):
        bm = re.search(r"batch=(\d+)", s)
        if bm:
            cur["idbatch"].add(int(bm.group(1)))
    m = op_pat.match(s)
    if m:
        cur["nops"] += 1
        cur["opsum"] += float(m.group(4))

print(f"blocks: {len(blocks)}", flush=True)
for i, b in enumerate(blocks):
    print(f"blk {i:2}: total={b['total']} "
          f"opsum={b['opsum']:.0f} nops={b['nops']} "
          f"flash_q={b['flash']} idbatch={sorted(b['idbatch'])} "
          f"head={b['head']}", flush=True)
print("BATCH2-PERF-BLOCKS DONE", flush=True)
