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
pkg = os.path.join(PROFILE, "AppData", "Local", "Packages")
print("=== vhdx/vhd hunt under Packages ===", flush=True)
try:
    for name in sorted(os.listdir(pkg)):
        pdir = os.path.join(pkg, name)
        if not os.path.isdir(pdir):
            continue
        for root, dirs, files in os.walk(pdir):
            for f in files:
                if f.lower().endswith((".vhdx", ".vhd")):
                    fp = os.path.join(root, f)
                    try:
                        print(f"VHDX {os.path.getsize(fp)} {fp}", flush=True)
                    except Exception:
                        pass
except Exception as e:
    print("walk err", e, flush=True)

print("=== top Packages by size (>200MB) ===", flush=True)
try:
    for name in sorted(os.listdir(pkg)):
        pdir = os.path.join(pkg, name)
        if os.path.isdir(pdir):
            sz = ps_size(pdir)
            if sz and sz > 200_000_000:
                print(f"PKG {sz} {pdir}", flush=True)
except Exception as e:
    print("pkg err", e, flush=True)

print("=== other vhdx under profile (depth-limited roots) ===", flush=True)
for base in [os.path.join(PROFILE, "AppData", "Local"),
             os.path.join(PROFILE, "Documents"),
             os.path.join(PROFILE, "Downloads")]:
    if not os.path.isdir(base):
        continue
    for root, dirs, files in os.walk(base):
        if "Packages" in root:
            continue
        for f in files:
            if f.lower().endswith((".vhdx", ".vhd")):
                fp = os.path.join(root, f)
                try:
                    print(f"VHDX2 {os.path.getsize(fp)} {fp}", flush=True)
                except Exception:
                    pass
print("P2E DONE", flush=True)
