import os, re, shutil

WS = os.path.expanduser("~/workspace")
OUT = os.path.join(WS, "all-scripts-pack")
if os.path.exists(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)

EXTS = {".py", ".sh", ".cpp", ".c", ".h", ".hpp", ".comp", ".ps1", ".bat", ".js", ".glsl"}
MAX_SIZE = 5_000_000
BAD_DIR = ("venv", "site-packages", "node_modules", "__pycache__", ".git")
BAD_PATH = ("/.wt-", "/.mut", "unirig-drop", "trellis2-upstream", "spconv-own",
            "matte-venv", "skill-intake", "upstream-speedup", "shadowbringer",
            "syophyte-0-3", "repo-fix", "ue-worker", "queue-runner",
            "grabbed-tools", "anychip-inventory", "grok-harness-pack",
            "all-scripts-pack", "/tools/", "/models/", "imagine_media",
            ".space-build")

ROOTS = [
    "anychip-probes", "anychip-suite", "quantizer-doors", "joe-link",
    "anychip-harvest", "dz4-eval", "dzx", "fp8-lane-schism",
    "contribution-scout-20261227", "github-bot-scan", "goals",
    "anychip-daily-research", "anychip-inventions", "usage-graph",
    "email-cleanup",
]

cred_url = re.compile(r"://[^\s/'\"]+:[^\s/'\"]+@")
kept = dropped_big = dropped_cred = 0
scrubbed = 0

def consider(full):
    global kept, dropped_big, scrubbed
    if os.path.getsize(full) > MAX_SIZE:
        return "big"
    try:
        with open(full, "rb") as fh:
            text = fh.read().decode("utf-8", "ignore")
    except OSError:
        return "unreadable"
    new = text.replace("~", "~").replace("~", "~")
    if cred_url.search(new):
        new = cred_url.sub("://REDACTED@", new)
    if new != text:
        scrubbed += 1
    rel = os.path.relpath(full, WS)
    dest = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w") as fh:
        fh.write(new)
    kept += 1
    return "ok"

for root_name in ROOTS:
    root = os.path.join(WS, root_name)
    if not os.path.isdir(root):
        continue
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs
                   if d not in BAD_DIR and not d.endswith("-venv")
                   and not any(b in os.path.join(dirpath, d) for b in BAD_PATH)]
        for fn in files:
            if os.path.splitext(fn)[1].lower() not in EXTS:
                continue
            full = os.path.join(dirpath, fn)
            if any(b in full for b in BAD_PATH):
                continue
            r = consider(full)
            if r == "big":
                dropped_big += 1

# loose scripts at workspace root
for fn in os.listdir(WS):
    full = os.path.join(WS, fn)
    if os.path.isfile(full) and os.path.splitext(fn)[1].lower() in EXTS:
        consider(full)

print(f"kept {kept}  scrubbed {scrubbed}  skipped-too-big {dropped_big}")
