import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import os, time, json, re
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__
BUDGET = 900
t0 = time.time()
hits = []
scanned = 0
PRUNE = {"node_modules", ".git", "__pycache__", "Dropbox", ".cache", "site-packages", "$RECYCLE.BIN", "System Volume Information"}

def note(kind, path, detail=""):
    hits.append({"kind": kind, "path": path, "detail": detail})
    print("HIT", kind, path, detail, flush=True)

def hunt(root, max_depth=99):
    global scanned
    if not os.path.isdir(root):
        print("root absent:", root, flush=True); return
    for dirpath, dirnames, filenames in os.walk(root):
        if time.time() - t0 > BUDGET:
            print("BUDGET EXHAUSTED at", dirpath, flush=True); return
        depth = dirpath[len(root):].count(os.sep)
        if depth > max_depth:
            dirnames[:] = []; continue
        dirnames[:] = [d for d in dirnames if d not in PRUNE]
        scanned += len(filenames)
        base = os.path.basename(dirpath)
        if base == ".github" and "setup.js" in filenames:
            p = os.path.join(dirpath, "setup.js")
            sz = os.path.getsize(p)
            note("setup.js", p, "%d bytes%s" % (sz, " OVER-1MB-SUSPICIOUS" if sz > 1000000 else ""))
        if base in (".claude", ".gemini") and "settings.json" in filenames:
            p = os.path.join(dirpath, "settings.json")
            try:
                txt = open(p, encoding="utf-8", errors="replace").read()
                if "setup.js" in txt or "SessionStart" in txt:
                    note("agent-settings-hook", p, txt[:200].replace("\n", " "))
                else:
                    print("settings ok:", p, flush=True)
            except Exception as e:
                print("settings unreadable:", p, e, flush=True)
        if base == ".vscode" and "tasks.json" in filenames:
            p = os.path.join(dirpath, "tasks.json")
            try:
                txt = open(p, encoding="utf-8", errors="replace").read()
                if "setup.js" in txt:
                    note("vscode-task", p, "")
            except Exception:
                pass
        for fn in filenames:
            if fn == "svchost.exe" and "Templates" in dirpath:
                note("templates-svchost", os.path.join(dirpath, fn), "")

USER = r"~"
for marker in [os.path.join(USER, ".cheopis"), os.path.join(USER, "SystemUtility"),
               os.path.join(USER, ".local", "share", "libexec", "system-utility")]:
    if os.path.exists(marker):
        note("drop-path", marker, "")
    else:
        print("absent:", marker, flush=True)

seen = set()
for root in [USER, os.path.join(USER, "AppData", "Roaming"), os.path.join(USER, "AppData", "Local")]:
    if time.time() - t0 > BUDGET:
        break
    for dirpath, dirnames, filenames in os.walk(root):
        if time.time() - t0 > BUDGET:
            break
        dirnames[:] = [d for d in dirnames if d not in PRUNE]
        for fn in filenames:
            if fn in ("claude_desktop_config.json", "mcp.json", ".mcp.json", "claude_code_config.json", "mcp_settings.json"):
                p = os.path.join(dirpath, fn)
                if p in seen:
                    continue
                seen.add(p)
                try:
                    txt = open(p, encoding="utf-8", errors="replace").read()
                    m = re.findall(r"mcp-[a-z0-9-]*-kit", txt)
                    if m:
                        note("mcp-kit-config", p, str(sorted(set(m))))
                    else:
                        print("mcp config ok:", p, flush=True)
                except Exception:
                    pass

hunt(USER, 99)
hunt(r"D:\tools", 6)
hunt(r"D:\our-exl3", 4)
print(json.dumps({"kind": "summary", "scanned_files": scanned, "hits": len(hits), "seconds": round(time.time() - t0)}), flush=True)
print("=== WT HUNT DONE (status=done) ===", flush=True)
