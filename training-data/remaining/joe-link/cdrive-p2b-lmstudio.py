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

def size_children(base, tag):
    try:
        names = sorted(os.listdir(base))
    except Exception as e:
        print(f"{tag} LISTERR {base} {e}", flush=True)
        return
    for name in names:
        p = os.path.join(base, name)
        if os.path.isdir(p):
            print(f"{tag} {ps_size(p)} {p}", flush=True)
        else:
            try:
                sz = os.path.getsize(p)
                if sz > 50_000_000:
                    print(f"{tag} FILE {sz} {p}", flush=True)
            except Exception:
                pass

PROFILE = r"~"
lm = os.path.join(PROFILE, ".lmstudio")

print("=== .lmstudio children ===", flush=True)
size_children(lm, "LM")
print("=== .lmstudio/models children ===", flush=True)
size_children(os.path.join(lm, "models"), "LMM")
print("=== per-model (grandchildren) ===", flush=True)
models_dir = os.path.join(lm, "models")
try:
    for pub in sorted(os.listdir(models_dir)):
        pubdir = os.path.join(models_dir, pub)
        if os.path.isdir(pubdir):
            size_children(pubdir, "LMM2")
except Exception as e:
    print("models err", e, flush=True)

print("=== .cache children ===", flush=True)
size_children(os.path.join(PROFILE, ".cache"), "CACHE")
print("=== .unsloth children ===", flush=True)
size_children(os.path.join(PROFILE, ".unsloth"), "UNSLOTH")
print("P2B DONE", flush=True)
