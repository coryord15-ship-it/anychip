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

def top_children(base, tag, topn=20):
    res = []
    try:
        names = sorted(os.listdir(base))
    except Exception as e:
        print(f"{tag} LISTERR {e}", flush=True)
        return
    for name in names:
        p = os.path.join(base, name)
        if os.path.isdir(p):
            sz = ps_size(p)
            res.append((sz if sz is not None else -1, p))
    res.sort(reverse=True)
    for sz, p in res[:topn]:
        print(f"{tag} {sz} {p}", flush=True)
    rest = sum(s for s, _ in res[topn:] if s > 0)
    print(f"{tag} REST-SUM {rest} ({len(res)-topn} more folders)", flush=True)

PROFILE = r"~"
print("=== AppData\\Local top ===", flush=True)
top_children(os.path.join(PROFILE, "AppData", "Local"), "LOCAL")
print("=== AppData\\Roaming top ===", flush=True)
top_children(os.path.join(PROFILE, "AppData", "Roaming"), "ROAM")
print("=== Local\\Temp + Local\\Microsoft ===", flush=True)
for sub in [r"AppData\Local\Temp"]:
    p = os.path.join(PROFILE, sub)
    if os.path.isdir(p):
        print(f"KEY {ps_size(p)} {p}", flush=True)
print("P2D DONE", flush=True)
