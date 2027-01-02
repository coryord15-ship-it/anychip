import subprocess, sys, os

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def ps_size(path, timeout=1200):
    esc = path.replace("'", "''")
    cmd = ("$sum = (Get-ChildItem -LiteralPath '" + esc +
           "' -Recurse -File -Force -ErrorAction SilentlyContinue | "
           "Measure-Object -Property Length -Sum).Sum; "
           "if ($null -eq $sum) { $sum = 0 }; "
           "Write-Output (\"{0}|{1}\" -f $sum, '" + esc + "')")
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-Command", cmd],
            capture_output=True, text=True, timeout=timeout)
        for line in (r.stdout or "").strip().splitlines():
            if "|" in line:
                b, p = line.split("|", 1)
                return int(float(b))
        return None
    except Exception as e:
        print("ERR sizing", path, repr(e), flush=True)
        return None

PROFILE = r"~"
KEYWORDS = ["firecut", "twitch", "clip", "capture", "render", "stream",
            "obs", "vod"]

print("=== PHASE 4a: name hunt under profile (depth<=5) ===", flush=True)
hits = []
for root, dirs, files in os.walk(PROFILE):
    depth = root[len(PROFILE):].count(os.sep)
    if depth > 5:
        dirs[:] = []
        continue
    for d in list(dirs):
        low = d.lower()
        if any(k in low for k in KEYWORDS):
            hits.append(os.path.join(root, d))
for h in hits:
    print(f"HITDIR UNSIZED {h}", flush=True)

print("--- sizing hits > 50MB ---", flush=True)
for h in hits:
    sz = ps_size(h)
    print(f"HIT {sz} {h}", flush=True)

print("=== PHASE 4b: Videos breakdown ===", flush=True)
vid = os.path.join(PROFILE, "Videos")
if os.path.isdir(vid):
    for name in sorted(os.listdir(vid)):
        p = os.path.join(vid, name)
        if os.path.isdir(p):
            print(f"VID {ps_size(p)} {p}", flush=True)
        else:
            try:
                print(f"VID FILE {os.path.getsize(p)} {p}", flush=True)
            except Exception:
                pass

print("=== PHASE 4c: big media files under profile media folders (top 40 by size) ===", flush=True)
media_ext = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v")
big = []
for sub in ["Videos", "Downloads", "Documents", "Desktop", "Pictures"]:
    base = os.path.join(PROFILE, sub)
    if not os.path.isdir(base):
        continue
    for root, dirs, files in os.walk(base):
        for f in files:
            if f.lower().endswith(media_ext):
                fp = os.path.join(root, f)
                try:
                    big.append((os.path.getsize(fp), fp))
                except Exception:
                    pass
big.sort(reverse=True)
for sz, p in big[:40]:
    print(f"MEDIA {sz} {p}", flush=True)

print("=== PHASE 4d: D: Firecut context (read-only, NO action) ===", flush=True)
fc = r"D:\YourProject\Firecut"
if os.path.isdir(fc):
    print(f"FIRECUT-D {ps_size(fc)} {fc}", flush=True)
    for name in sorted(os.listdir(fc)):
        p = os.path.join(fc, name)
        if os.path.isdir(p):
            print(f"FIRECUT-D-SUB {ps_size(p)} {p}", flush=True)
        else:
            try:
                print(f"FIRECUT-D-FILE {os.path.getsize(p)} {p}", flush=True)
            except Exception:
                pass
else:
    print("FIRECUT-D MISSING", flush=True)

print("PHASE4 DONE", flush=True)
