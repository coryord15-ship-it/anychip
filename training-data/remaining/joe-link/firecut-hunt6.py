# firecut-hunt6.py -- when did Firecut start TODAY, and what does
# the Claude app corner hold? Log grep + scoped folder listings.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

log = r"D:\YourProject\Firecut\firecut.log"
print("=== TODAY'S FIRECUT START LINES ===", flush=True)
try:
    starts = []
    with open(log, "r", errors="replace") as f:
        for i, ln in enumerate(f):
            if ln.startswith("2026-11-28") and "dashboard at" in ln:
                starts.append((i, ln.strip()))
    for i, ln in starts:
        print(f"   line {i}: {ln}", flush=True)
    if not starts:
        print("   (no dashboard-start line today)", flush=True)
    if starts:
        first = starts[0][0]
        print(f"\n=== 12 LINES BEFORE TODAY'S FIRST START "
              f"(line {first}) ===", flush=True)
        lo = max(0, first - 12)
        with open(log, "r", errors="replace") as f:
            for j, ln in enumerate(f):
                if lo <= j < first:
                    print("   " + ln.rstrip(), flush=True)
                if j >= first:
                    break
except OSError as e:
    print(f"<{e}>", flush=True)

print("\n=== CLAUDE APP DATA (one level, names only) ===", flush=True)
for root in [r"~\AppData\Roaming\Claude",
             r"~\AppData\Local\Claude",
             r"~\AppData\Local\AnthropicClaude"]:
    if os.path.isdir(root):
        try:
            for e in sorted(os.listdir(root)):
                print(f"   {os.path.join(root, e)}", flush=True)
        except OSError as e:
            print(f"   <{root}: {e}>", flush=True)
    else:
        print(f"   (absent: {root})", flush=True)

print("\nHUNT6 DONE", flush=True)
