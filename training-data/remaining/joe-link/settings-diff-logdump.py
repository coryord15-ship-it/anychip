# settings-diff-logdump.py -- dump the LM Studio server-log
# load section from the settings-diff-lm run (offset
# 1788705) so the effective llama.cpp settings can be read
# verbatim. Read-only. ASCII only.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOG = r"~\.lmstudio\server-logs\2026-11\2026-11-28.1.log"
OFFSET = 1788705
WINDOW = 200000

with open(LOG, "r", errors="replace") as f:
    f.seek(OFFSET)
    data = f.read(WINDOW)

lines = data.splitlines()
print(f"total lines in window: {len(lines)}", flush=True)
skip = ("prompt eval time", "eval time =", "total time =",
        "slot release", "slot update_slots", "on_idle")
n = 0
for i, line in enumerate(lines):
    low = line.lower()
    if any(s in low for s in skip):
        continue
    print(f"{i:4d}| {line[:250]}", flush=True)
    n += 1
    if n >= 450:
        print("... (line cap)", flush=True)
        break
print("LOGDUMP DONE", flush=True)
