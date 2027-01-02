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

def size_children(base, tag, topn=20):
    results = []
    try:
        names = sorted(os.listdir(base))
    except Exception as e:
        print(f"{tag} LISTERR {base} {e}", flush=True)
        return results
    for name in names:
        p = os.path.join(base, name)
        if os.path.isdir(p):
            sz = ps_size(p)
            results.append((sz if sz is not None else -1, p))
            print(f"{tag} {sz} {p}", flush=True)
    results.sort(reverse=True)
    print(f"--- {tag} TOP{topn} ---", flush=True)
    for sz, p in results[:topn]:
        print(f"{tag}TOP {sz} {p}", flush=True)
    return results

print("=== PHASE 3a: Program Files ===", flush=True)
size_children(r"C:\Program Files", "PF")
print("=== PHASE 3b: Program Files (x86) ===", flush=True)
size_children(r"C:\Program Files (x86)", "PFX")
print("=== PHASE 3c: ProgramData ===", flush=True)
size_children(r"C:\ProgramData", "PD")

print("=== PHASE 3d: Windows children (WinSxS overstates: hardlinks counted repeatedly) ===", flush=True)
size_children(r"C:\Windows", "WIN")

print("=== PHASE 3e: recycle / SVI ===", flush=True)
for p in [r"C:\$Recycle.Bin", r"C:\System Volume Information",
          r"C:\Recovery", r"C:\PerfLogs"]:
    if os.path.isdir(p):
        print(f"SYS {ps_size(p)} {p}", flush=True)
    else:
        print(f"SYS MISSING {p}", flush=True)

print("PHASE3 DONE", flush=True)
