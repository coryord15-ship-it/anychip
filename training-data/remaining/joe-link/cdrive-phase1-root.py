import subprocess, sys, os

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def ps_size(path):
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
            capture_output=True, text=True, timeout=1500)
        out = (r.stdout or "").strip().splitlines()
        for line in out:
            if "|" in line:
                b, p = line.split("|", 1)
                return int(float(b)), p
        return None, path
    except Exception as e:
        print("ERR sizing", path, repr(e), flush=True)
        return None, path

print("=== PHASE 1: C:\\ root ===", flush=True)

# Big root files
for name in ["pagefile.sys", "hiberfil.sys", "swapfile.sys"]:
    p = "C:\\" + name
    try:
        sz = os.path.getsize(p)
        print(f"ROOTFILE {sz} {p}", flush=True)
    except Exception as e:
        print(f"ROOTFILE MISSING/ERR {p} {e}", flush=True)

# Root folders
try:
    entries = sorted(os.listdir("C:\\"))
except Exception as e:
    entries = []
    print("listdir err", e, flush=True)

for name in entries:
    p = os.path.join("C:\\", name)
    if os.path.isdir(p):
        sz, _ = ps_size(p)
        print(f"ROOTDIR {sz} {p}", flush=True)
    else:
        try:
            sz = os.path.getsize(p)
            if sz > 100_000_000:
                print(f"ROOTFILE {sz} {p}", flush=True)
        except Exception:
            pass

# Drive totals
import shutil
t = shutil.disk_usage("C:\\")
print(f"DRIVE total={t.total} used={t.used} free={t.free}", flush=True)
print("PHASE1 DONE", flush=True)
