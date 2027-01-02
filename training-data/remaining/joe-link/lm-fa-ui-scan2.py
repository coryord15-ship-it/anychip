# lm-fa-ui-scan2.py -- Targeted scan of LM Studio's
# unpacked webpack bundles (resources\app\.webpack)
# for flashAttention surfaces: config-field schema
# definitions (key + label + default) vs spawn/engine
# plumbing only. Compact classified output.
# Read-only. ASCII only.
import glob
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = r"C:\Program Files\LM Studio\resources\app\.webpack"
TOKS = [b"flashAttention", b"Flash Attention",
        b"flash-attention"]


def clean(raw):
    txt = raw.decode("utf-8", errors="replace")
    txt = re.sub(r"[^\x20-\x7e]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


files = sorted(glob.glob(os.path.join(BASE, "**", "*.js"),
                         recursive=True))
print(f"bundle files under .webpack: {len(files)}",
      flush=True)

schema_ctx = []   # window mentions llm.load (field def)
label_ctx = []    # window has label/displayName/title
other_ctx = []
per_file = []
for p in files:
    try:
        with open(p, "rb") as f:
            data = f.read()
    except OSError:
        continue
    counts = {}
    for tok in TOKS:
        start = 0
        while True:
            i = data.find(tok, start)
            if i < 0:
                break
            counts[tok] = counts.get(tok, 0) + 1
            lo = max(0, i - 500)
            hi = min(len(data), i + len(tok) + 500)
            ctx = clean(data[lo:hi])
            if tok == b"flashAttention":
                if "llm.load" in ctx:
                    schema_ctx.append(
                        (os.path.basename(p), ctx))
                elif ("label" in ctx or "displayName" in ctx
                      or "title" in ctx):
                    label_ctx.append(
                        (os.path.basename(p), ctx))
                else:
                    other_ctx.append(
                        (os.path.basename(p), ctx))
            start = i + 1
    if counts:
        per_file.append(
            (p.replace(BASE, ".webpack"), counts))

print("\nper-file hit counts:", flush=True)
for p, c in per_file:
    print(f"  {p}: "
          + ", ".join(f"{k.decode()}={v}"
                      for k, v in c.items()), flush=True)

print(f"\nflashAttention contexts with 'llm.load' "
      f"(schema/key class): {len(schema_ctx)}",
      flush=True)
seen = set()
shown = 0
for name, ctx in schema_ctx:
    key = ctx[:120]
    if key in seen:
        continue
    seen.add(key)
    print(f"  [{name}] ...{ctx[:900]}...", flush=True)
    shown += 1
    if shown >= 5:
        break

print(f"\nflashAttention contexts with label words "
      f"(no llm.load): {len(label_ctx)}", flush=True)
for name, ctx in label_ctx[:3]:
    print(f"  [{name}] ...{ctx[:900]}...", flush=True)

print(f"\nother flashAttention contexts: "
      f"{len(other_ctx)}", flush=True)
for name, ctx in other_ctx[:3]:
    print(f"  [{name}] ...{ctx[:700]}...", flush=True)

print("LM-FA-UI-SCAN2 DONE", flush=True)
