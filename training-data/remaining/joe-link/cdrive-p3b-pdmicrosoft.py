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

def is_junction(p):
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Item -LiteralPath '" + p.replace("'", "''") +
             "' -Force).LinkType"],
            capture_output=True, text=True, timeout=60)
        return (r.stdout or "").strip()
    except Exception:
        return "?"

base = r"C:\ProgramData\Microsoft"
print("=== ProgramData\\Microsoft children ===", flush=True)
res = []
try:
    for name in sorted(os.listdir(base)):
        p = os.path.join(base, name)
        if os.path.isdir(p):
            lt = is_junction(p)
            sz = ps_size(p)
            res.append((sz if sz is not None else -1, p, lt))
            print(f"PDM {sz} LINK={lt} {p}", flush=True)
except Exception as e:
    print("err", e, flush=True)
res.sort(reverse=True)
print("--- PDM TOP10 ---", flush=True)
for sz, p, lt in res[:10]:
    print(f"PDMTOP {sz} LINK={lt} {p}", flush=True)

# Drill the biggest real child one more level
if res:
    big = res[0][1]
    print(f"=== drill {big} ===", flush=True)
    try:
        for name in sorted(os.listdir(big)):
            p = os.path.join(big, name)
            if os.path.isdir(p):
                print(f"PDM2 {ps_size(p)} {p}", flush=True)
    except Exception as e:
        print("drill err", e, flush=True)
print("P3B DONE", flush=True)
