import subprocess, sys, os, struct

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

print("=== Public children ===", flush=True)
pub = r"C:\Users\Public"
try:
    for name in sorted(os.listdir(pub)):
        p = os.path.join(pub, name)
        if os.path.isdir(p):
            print(f"PUB {ps_size(p)} {p}", flush=True)
        else:
            try:
                sz = os.path.getsize(p)
                if sz > 50_000_000:
                    print(f"PUB FILE {sz} {p}", flush=True)
            except Exception:
                pass
except Exception as e:
    print("pub err", e, flush=True)

print("=== Recycle Bin: top deleted items + original paths ===", flush=True)
rb = r"C:\$Recycle.Bin\S-1-5-21-917416168-1232662827-1779647487-1001"

def parse_i(ipath):
    try:
        with open(ipath, "rb") as f:
            data = f.read()
        if len(data) < 28:
            return None
        ver = struct.unpack("<q", data[0:8])[0]
        if ver == 2:
            pathlen = struct.unpack("<i", data[24:28])[0]
            raw = data[28:28 + pathlen * 2]
        else:
            raw = data[24:]
        return raw.decode("utf-16-le", errors="replace").rstrip("\x00")
    except Exception:
        return None

items = []
try:
    for name in os.listdir(rb):
        if name.startswith("$R"):
            p = os.path.join(rb, name)
            if os.path.isdir(p):
                items.append((ps_size(p), name))
            else:
                try:
                    items.append((os.path.getsize(p), name))
                except Exception:
                    pass
except Exception as e:
    print("rb err", e, flush=True)
items.sort(reverse=True)
print(f"RB ITEM COUNT {len(items)}", flush=True)
for sz, name in items[:30]:
    iname = "$I" + name[2:]
    orig = parse_i(os.path.join(rb, iname))
    print(f"RBITEM {sz} {name} ORIG={orig}", flush=True)
rest = sum(s for s, _ in items[30:] if s)
print(f"RBITEM REST-SUM {rest} ({max(0, len(items)-30)} more items)",
      flush=True)
print("P2H DONE", flush=True)
