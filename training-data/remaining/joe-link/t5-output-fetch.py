# t5-output-fetch.py -- print the head + verdicts
# sections of the t5-bench job output (the client
# status tail truncated the middle). ASCII only.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

JOB = r"D:\Dropbox\Dropbox\joe-link\jobs\20261129-144124-t5-bench"
path = os.path.join(JOB, "output.txt")
print("exists:", os.path.isfile(path), path, flush=True)
if not os.path.isfile(path):
    base = r"D:\Dropbox\Dropbox\joe-link\jobs"
    for d in sorted(os.listdir(base)):
        if "t5-bench" in d:
            print("candidate:", d, os.listdir(
                os.path.join(base, d)), flush=True)
    sys.exit(0)

with open(path, encoding="utf-8", errors="replace") as f:
    lines = f.read().splitlines()
print(f"total lines: {len(lines)}", flush=True)
print("=== HEAD (up to RUN run1) ===", flush=True)
for ln in lines:
    if ln.startswith("RUN run1"):
        break
    print(ln, flush=True)
print("=== VERDICTS BLOCK ===", flush=True)
show = False
for ln in lines:
    if ln.startswith("=== VERDICTS ==="):
        show = True
    if ln.startswith("=== final state ==="):
        break
    if show:
        print(ln, flush=True)
print("FETCH DONE", flush=True)
