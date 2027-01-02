import os, glob

CONFIG = __CFG__  # fill_submit placeholder (unused)

TREES = [r"D:\tools\bisect30039", r"D:\tools\llama-28867", r"D:\tools\llama-loyal"]
for t in TREES:
    print("TREE", t, flush=True)
    hits = []
    for p in glob.glob(os.path.join(t, "**", "*.py"), recursive=True):
        if "venv" in p or "__pycache__" in p:
            continue
        try:
            txt = open(p, encoding="utf-8", errors="ignore").read().lower()
        except Exception:
            continue
        if "glimmer" in txt:
            hits.append(os.path.relpath(p, t))
    for h in hits[:25]:
        print("  PY_GLIMMER", h, flush=True)
    print("  PY_GLIMMER_COUNT", len(hits), flush=True)
    # where would a converter class register? look for the arch name string in any file type
    reg = []
    for p in glob.glob(os.path.join(t, "**", "*.py"), recursive=True):
        if "venv" in p or "__pycache__" in p:
            continue
        try:
            txt = open(p, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        if "MuseGlimmer" in txt or "MUSE_GLIMMER" in txt:
            reg.append(os.path.relpath(p, t))
    for h in reg[:25]:
        print("  REG", h, flush=True)
    git = os.path.join(t, ".git", "HEAD")
    print("  HAS_GIT", os.path.exists(git), flush=True)
print("=== GLIMMER DEEPSEARCH DONE ===", flush=True)
