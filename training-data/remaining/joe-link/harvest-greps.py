# harvest-greps.py -- pull the full prefill table out of
# the q3-prefill job's own output file, and check the Q3
# ROCm server log for the rocBLASLt Tensile fallback line.
# Read-only. ASCII only.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = (r"D:\Dropbox\Dropbox\joe-link\jobs"
       r"\20261128-224934-q3-prefill\output.txt")
print("=== PREFILL FULL TABLE ===", flush=True)
try:
    with open(OUT, "r", errors="replace") as f:
        for line in f:
            low = line.lower()
            if ("pp512" in low or "pp4096" in low
                    or "config" in low or "peak" in low
                    or "--- ub" in low or "baseline" in low
                    or "ram free" in low or "rc=" in low):
                print("  " + line.rstrip()[:250], flush=True)
except OSError as e:
    print("  ERR", repr(e), flush=True)

TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
print("\n=== ROCM Q3 SERVER LOG: tensile/rocblas lines ===",
      flush=True)
path = os.path.join(TMP, "q3-rocm-server.log")
try:
    with open(path, "r", errors="replace") as f:
        lines = f.read().splitlines()
    print(f"  (log lines: {len(lines)})", flush=True)
    n = 0
    for line in lines:
        low = line.lower()
        if ("tensile" in low or "rocblas" in low
                or "offloaded" in low or "buffer size" in low
                or "kv self" in low or "flash" in low):
            print("  LOG: " + line.strip()[:230], flush=True)
            n += 1
            if n >= 40:
                print("  LOG: ... (cap)", flush=True)
                break
    if n == 0:
        print("  (no matching lines; first 15 log lines:)",
              flush=True)
        for line in lines[:15]:
            print("  LOG: " + line.strip()[:230], flush=True)
except OSError as e:
    print("  ERR", repr(e), flush=True)
print("HARVEST DONE", flush=True)
