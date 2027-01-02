import subprocess, sys, os

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def ps_size(path, timeout=1500):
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
print("=== profile standard folders ===", flush=True)
skip = set()
try:
    names = sorted(os.listdir(PROFILE))
except Exception as e:
    names = []
    print("listerr", e, flush=True)
for name in names:
    if name.startswith("."):
        continue
    p = os.path.join(PROFILE, name)
    if os.path.isdir(p):
        print(f"PROF2 {ps_size(p)} {p}", flush=True)
    else:
        try:
            sz = os.path.getsize(p)
            if sz > 50_000_000:
                print(f"PROF2 FILE {sz} {p}", flush=True)
        except Exception:
            pass
print("P2C DONE", flush=True)
