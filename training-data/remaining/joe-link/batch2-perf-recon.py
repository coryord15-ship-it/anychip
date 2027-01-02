# batch2-perf-recon.py -- inspect the format of
# D:\YourProject\moe-arm2\vk_perf.txt: sample
# lines, prefix histogram, lines with key op
# names. Read-only. ASCII only.
import collections
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RAW = r"D:\YourProject\moe-arm2\vk_perf.txt"

with open(RAW, encoding="utf-8", errors="replace") as f:
    lines = f.read().splitlines()
print("lines:", len(lines), flush=True)
print("=== first 45 lines ===", flush=True)
for ln in lines[:45]:
    print("  |", ln.rstrip()[:230], flush=True)

pref = collections.Counter()
for ln in lines:
    s = ln.strip()
    if s:
        pref[s.split(":")[0][:40]] += 1
print("=== line-prefix histogram (top 25) ===", flush=True)
for k, v in pref.most_common(25):
    print(f"  {v:6}  {k}", flush=True)

for key in ("MUL_MAT_ID", "MUL_MAT", "Total time",
            "FLASH_ATTN", "SOFT_MAX", "GET_ROWS"):
    hits = [ln for ln in lines if key in ln]
    print(f"=== lines containing {key!r}: {len(hits)} "
          f"(first 4) ===", flush=True)
    for ln in hits[:4]:
        print("  |", ln.rstrip()[:230], flush=True)

print("=== last 30 lines ===", flush=True)
for ln in lines[-30:]:
    print("  |", ln.rstrip()[:230], flush=True)
print("BATCH2-PERF-RECON DONE", flush=True)
