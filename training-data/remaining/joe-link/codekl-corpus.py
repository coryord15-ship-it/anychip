# codekl-corpus.py -- E3: build the code eval
# corpus. Whole files only, round-robin across
# the D:\YourProject project trees so the first
# ~40 chunks (the evaluated prefix, matching the
# general-text KL protocol) mix Python and C++.
# Target ~385 KB (kl-text.txt was 382,765 B).
# Writes corpus + manifest under moe-arm2.
# No GPU. ASCII only.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TREES = [r"D:\YourProject\gpu-driver-research",
         r"D:\YourProject\moe-arm2",
         r"D:\YourProject\prospector",
         r"D:\YourProject\Firecut",
         r"D:\YourProject\Logbard"]
EXTS = {".py", ".cpp", ".h", ".hpp", ".c", ".cc",
        ".cxx", ".hxx", ".cu", ".cuh"}
SKIP_PARTS = {"venv", "venv-rocm10", "site-packages",
              ".git", "__pycache__", "node_modules",
              ".venv", "env"}
MAXFILE = 150000
TARGET = 385000
OUT = r"D:\YourProject\moe-arm2\kl-code-text.txt"
MANIFEST = r"D:\YourProject\moe-arm2\kl-code-manifest.txt"


def collect(root):
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_PARTS)
        for fn in sorted(filenames):
            if os.path.splitext(fn)[1].lower() not in EXTS:
                continue
            fp = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                continue
            if 0 < sz <= MAXFILE:
                files.append((fp, sz))
    return files


per_tree = [collect(t) for t in TREES]
for t, fs in zip(TREES, per_tree):
    print(f"{t}: {len(fs)} files, "
          f"{sum(s for _, s in fs)} bytes", flush=True)

# round-robin interleave, whole files, until TARGET
chosen = []
total = 0
idx = [0] * len(per_tree)
active = True
while active and total < TARGET:
    active = False
    for ti, fs in enumerate(per_tree):
        if total >= TARGET:
            break
        if idx[ti] < len(fs):
            active = True
            fp, sz = fs[idx[ti]]
            idx[ti] += 1
            chosen.append((fp, sz))
            total += sz + 2  # "\n\n" separator

parts = []
for fp, _ in chosen:
    with open(fp, "r", encoding="utf-8",
              errors="replace") as f:
        parts.append(f.read())
text = "\n\n".join(parts)
with open(OUT, "w", encoding="utf-8") as f:
    f.write(text)
nbytes = os.path.getsize(OUT)

lines = []
lines.append("E3 code-domain KL corpus manifest")
lines.append(f"corpus file: {OUT}")
lines.append(f"total bytes: {nbytes}")
lines.append(f"files included: {len(chosen)}")
lines.append("order: round-robin across trees in "
             "this order: " + "; ".join(TREES))
lines.append("separator: blank line between files; "
             "whole files only, no truncation")
lines.append("approx evaluated prefix: first ~82,000 "
             "bytes (~40 chunks x 512 tokens at "
             "~4 B/token; exact boundary is the "
             "tokenizer's)")
lines.append("")
cum = 0
for i, (fp, sz) in enumerate(chosen, 1):
    cum += sz + 2
    mark = "  <-- in approx evaluated prefix" \
        if cum <= 82000 else ""
    lines.append(f"{i:3d}. {sz:>7} B  cum {cum:>7}  "
                 f"{fp}{mark}")
with open(MANIFEST, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"\ncorpus written: {OUT} = {nbytes} bytes, "
      f"{len(chosen)} files, ~{nbytes // 4} tokens "
      f"at 4 B/token", flush=True)
print(f"manifest: {MANIFEST}", flush=True)
print("\n".join(lines[:10]), flush=True)
for ln in lines[10:]:
    print(ln, flush=True)
print("CODEKL-CORPUS DONE", flush=True)
