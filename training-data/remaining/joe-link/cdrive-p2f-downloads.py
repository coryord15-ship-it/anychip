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

print("=== Downloads children ===", flush=True)
dl = os.path.join(PROFILE, "Downloads")
res = []
try:
    for name in sorted(os.listdir(dl)):
        p = os.path.join(dl, name)
        if os.path.isdir(p):
            sz = ps_size(p)
            res.append((sz if sz is not None else -1, p))
        else:
            try:
                res.append((os.path.getsize(p), p))
            except Exception:
                pass
except Exception as e:
    print("dl err", e, flush=True)
res.sort(reverse=True)
for sz, p in res[:30]:
    print(f"DL {sz} {p}", flush=True)

print("=== C:\\Users children ===", flush=True)
try:
    for name in sorted(os.listdir(r"C:\Users")):
        p = os.path.join(r"C:\Users", name)
        if os.path.isdir(p):
            print(f"USR {ps_size(p)} {p}", flush=True)
except Exception as e:
    print("usr err", e, flush=True)

print("=== Recycle Bin contents sample (top files in Cory SID) ===", flush=True)
rb = r"C:\$Recycle.Bin\S-1-5-21-917416168-1232662827-1779647487-1001"
big = []
if os.path.isdir(rb):
    for root, dirs, files in os.walk(rb):
        for f in files:
            if f.startswith("$R"):
                fp = os.path.join(root, f)
                try:
                    big.append((os.path.getsize(fp), fp))
                except Exception:
                    pass
    big.sort(reverse=True)
    for sz, p in big[:25]:
        print(f"RBFILE {sz} {p}", flush=True)
    print(f"RBFILE COUNT {len(big)}", flush=True)
print("P2F DONE", flush=True)
