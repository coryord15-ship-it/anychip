# settings-diff-logdump2.py -- print ONLY the first 45
# lines of the load window (the llama.cpp init section).
# Read-only. ASCII only.
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOG = r"~\.lmstudio\server-logs\2026-11\2026-11-28.1.log"
OFFSET = 1788705

with open(LOG, "r", errors="replace") as f:
    f.seek(OFFSET)
    data = f.read(60000)

for i, line in enumerate(data.splitlines()[:45]):
    print(f"{i:3d}| {line[:280]}", flush=True)
print("LOGDUMP2 DONE", flush=True)
