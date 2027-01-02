# lm-fa-ui-check.py -- Condensed follow-up to
# lm-fa-fix-apply Phase 1: settle whether LM Studio
# exposes flash attention as a human-visible GUI
# setting. Prints ONLY compact, classified evidence
# (counts + the few most informative contexts) so the
# whole result fits in a job output tail.
# Read-only. ASCII only.
import glob
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
LMS = os.path.join(USER, ".lmstudio")


def clean(raw):
    txt = raw.decode("utf-8", errors="replace")
    txt = re.sub(r"[^\x20-\x7e]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def scan(path, tokens, ctx=300):
    hits = {t: [] for t in tokens}
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        print(f"  cannot read {path}: {e}", flush=True)
        return hits
    print(f"  scanned {path} ({len(data)} bytes)",
          flush=True)
    for tok in tokens:
        start = 0
        while True:
            i = data.find(tok, start)
            if i < 0:
                break
            lo = max(0, i - ctx)
            hi = min(len(data), i + len(tok) + ctx)
            hits[tok].append(clean(data[lo:hi]))
            start = i + 1
    return hits


TOKS = [b"flashAttention", b"Flash Attention"]
res_dirs = []
for d in (r"C:\Program Files\LM Studio",
          os.path.join(USER, "AppData", "Local",
                       "Programs", "LM Studio")):
    r = os.path.join(d, "resources")
    if os.path.isdir(r):
        res_dirs.append(r)

all_hits = {}
for r in res_dirs:
    for p in sorted(glob.glob(os.path.join(r, "*.asar"))
                    + glob.glob(os.path.join(r, "*.js"))):
        h = scan(p, TOKS)
        for t, lst in h.items():
            all_hits.setdefault(t, []).extend(lst)

for t in TOKS:
    lst = all_hits.get(t, [])
    print(f"\nTOKEN {t.decode()}: {len(lst)} hits",
          flush=True)
    labeled = [c for c in lst
               if ("label" in c or "displayName" in c
                   or "title" in c or "description" in c)]
    keyed = [c for c in lst if "llm.load" in c]
    print(f"  with UI-label words nearby: {len(labeled)}",
          flush=True)
    for c in labeled[:4]:
        print("   L:", c[:600], flush=True)
    print(f"  with full config key nearby: {len(keyed)}",
          flush=True)
    for c in keyed[:4]:
        print("   K:", c[:600], flush=True)
    if lst and not labeled and not keyed:
        for c in lst[:3]:
            print("   C:", c[:600], flush=True)

print("\n-- backend extension files mentioning "
      "flashAttention (exact) --", flush=True)
n = 0
for p in glob.glob(os.path.join(
        LMS, "extensions", "**", "*"), recursive=True):
    if not os.path.isfile(p):
        continue
    if os.path.getsize(p) > 60_000_000:
        continue
    try:
        with open(p, "rb") as f:
            data = f.read()
    except OSError:
        continue
    if b"flashAttention" in data:
        n += 1
        print(f"  FILE: {p}", flush=True)
        for m in re.finditer(b"flashAttention", data):
            lo = max(0, m.start() - 200)
            hi = min(len(data), m.end() + 200)
            print("   ...", clean(data[lo:hi])[:450],
                  flush=True)
            break
print(f"  extension files with exact token: {n}",
      flush=True)

print("\n-- global settings files --", flush=True)
for p in (os.path.join(LMS, "settings.json"),
          os.path.join(LMS, ".internal", "settings.json")):
    if os.path.exists(p):
        with open(p, errors="replace") as f:
            txt = f.read()
        fl = [ln.strip()[:200] for ln in txt.splitlines()
              if "flash" in ln.lower()
              or "ttention" in ln]
        print(f"  {p}: {len(txt)} chars; flash lines: "
              f"{fl}", flush=True)
    else:
        print(f"  {p}: (absent)", flush=True)

print("LM-FA-UI-CHECK DONE", flush=True)
