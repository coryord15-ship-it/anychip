import os, pathlib

def log(*a):
    print(*a, flush=True)

home = pathlib.Path.home()
candidates = [home / "Desktop", home / "OneDrive" / "Desktop"]
desktops = [d for d in candidates if d.is_dir()]
log("DESKTOPS:", [str(d) for d in desktops])

KEEP_EXACT = "WALK THE TREE - PICK A BUILD.bat"

for desk in desktops:
    bats = sorted([p for p in desk.iterdir() if p.is_file() and p.suffix.lower() == ".bat"], key=lambda p: p.name.lower())
    log("LIST", str(desk), "count", len(bats))
    for b in bats:
        log("  FOUND:", b.name)
    deleted, kept, left = [], [], []
    for b in bats:
        name = b.name
        if name == KEEP_EXACT:
            kept.append(name)
            continue
        if name.upper().startswith("WALK THE TREE"):
            try:
                b.unlink()
                deleted.append(name)
                log("  DELETED:", name)
            except Exception as e:
                left.append(name + " (DELETE FAILED: %r)" % e)
                log("  DELETE FAILED:", name, repr(e))
        else:
            left.append(name)
            log("  LEFT ALONE (not a walk launcher):", name)
    remain = sorted([p.name for p in desk.iterdir() if p.is_file() and p.suffix.lower() == ".bat"], key=str.lower)
    log("RESULT", str(desk))
    log("  DELETED_LIST:", deleted)
    log("  KEPT_LAUNCHER:", kept)
    log("  LEFT_ALONE:", left)
    log("  REMAINING_BATS:", remain)
log("DONE")
