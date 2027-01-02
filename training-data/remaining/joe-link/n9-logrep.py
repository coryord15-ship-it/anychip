# n9-logrep.py -- extract the informative error lines from the
# saved build log. ASCII only.
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOG = r"D:\YourProject\moe-arm2\pr32395-build\build-log.txt"
with open(LOG, errors="replace") as f:
    lines = f.read().splitlines()
print("log lines:", len(lines), flush=True)

pat = re.compile(r"(ERROR:|error :|cannot compile|failed|"
                 r"glslc\.exe|glslang\.exe|vulkan-shaders-gen:)")
seen = {}
for i, ln in enumerate(lines):
    s = ln.strip()
    if not s or "MSB8066" in s or ".rule" in s:
        continue
    if pat.search(s):
        key = re.sub(r"^\d+>", "", s)[:110]
        if key not in seen:
            seen[key] = i
            print(f"[{i}] {s[:300]}", flush=True)
    if len(seen) >= 25:
        break
print("\nN9-LOGREP DONE", flush=True)
