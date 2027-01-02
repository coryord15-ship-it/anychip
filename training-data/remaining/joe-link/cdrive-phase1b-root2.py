import subprocess, sys, os, shutil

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

print("=== PHASE 1b: remaining root dirs ===", flush=True)
for p in [r"C:\ProgramData", r"C:\Recovery",
          r"C:\System Volume Information", r"C:\Users", r"C:\Windows"]:
    print(f"ROOTDIR {ps_size(p)} {p}", flush=True)

print("=== Recycle Bin per-SID ===", flush=True)
rb = r"C:\$Recycle.Bin"
try:
    for name in sorted(os.listdir(rb)):
        p = os.path.join(rb, name)
        if os.path.isdir(p):
            print(f"RB {ps_size(p)} {p}", flush=True)
except Exception as e:
    print("rb err", e, flush=True)

t = shutil.disk_usage("C:\\")
print(f"DRIVE total={t.total} used={t.used} free={t.free}", flush=True)
print("PHASE1B DONE", flush=True)
