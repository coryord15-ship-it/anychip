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

def size_children(base, tag, limit=None, min_bytes=0):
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
        else:
            try:
                sz = os.path.getsize(p)
            except Exception:
                sz = 0
            if sz >= min_bytes:
                results.append((sz, p))
                print(f"{tag} FILE {sz} {p}", flush=True)
    results.sort(reverse=True)
    return results

PROFILE = r"~"

print("=== PHASE 2a: profile top level ===", flush=True)
size_children(PROFILE, "PROF")

print("=== PHASE 2b: .lmstudio ===", flush=True)
lm = os.path.join(PROFILE, ".lmstudio")
size_children(lm, "LM")
print("--- .lmstudio/models children ---", flush=True)
size_children(os.path.join(lm, "models"), "LMMODELS")
print("--- .lmstudio/models grand-children (per model) ---", flush=True)
models_dir = os.path.join(lm, "models")
try:
    for pub in sorted(os.listdir(models_dir)):
        pubdir = os.path.join(models_dir, pub)
        if os.path.isdir(pubdir):
            size_children(pubdir, "LMMODEL2")
except Exception as e:
    print("models listerr", e, flush=True)

print("=== PHASE 2c: AppData Local top ===", flush=True)
local = os.path.join(PROFILE, "AppData", "Local")
res = size_children(local, "LOCAL")
print("--- LOCAL TOP15 ---", flush=True)
for sz, p in res[:15]:
    print(f"LOCALTOP {sz} {p}", flush=True)

print("=== PHASE 2d: AppData Roaming top ===", flush=True)
roam = os.path.join(PROFILE, "AppData", "Roaming")
res = size_children(roam, "ROAM")
print("--- ROAM TOP15 ---", flush=True)
for sz, p in res[:15]:
    print(f"ROAMTOP {sz} {p}", flush=True)

print("=== PHASE 2e: Packages + vhdx hunt ===", flush=True)
pkg = os.path.join(local, "Packages")
try:
    for name in sorted(os.listdir(pkg)):
        pdir = os.path.join(pkg, name)
        if not os.path.isdir(pdir):
            continue
        # find vhdx under this package
        for root, dirs, files in os.walk(pdir):
            for f in files:
                if f.lower().endswith((".vhdx", ".vhd")):
                    fp = os.path.join(root, f)
                    try:
                        print(f"VHDX {os.path.getsize(fp)} {fp}", flush=True)
                    except Exception:
                        pass
        sz = ps_size(pdir)
        if sz and sz > 500_000_000:
            print(f"PKG {sz} {pdir}", flush=True)
except Exception as e:
    print("pkg err", e, flush=True)

print("=== PHASE 2f: key profile folders ===", flush=True)
for sub in ["Downloads", "Documents", "Desktop", "Videos", "Pictures",
            "AppData\\Local\\Temp", "Dropbox", "OneDrive"]:
    p = os.path.join(PROFILE, sub)
    if os.path.isdir(p):
        print(f"KEY {ps_size(p)} {p}", flush=True)
    else:
        print(f"KEY MISSING {p}", flush=True)

print("PHASE2 DONE", flush=True)
