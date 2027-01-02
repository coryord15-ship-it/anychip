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

base = r"C:\ProgramData\Microsoft\Windows\Containers"
print("=== Containers children ===", flush=True)
try:
    for name in sorted(os.listdir(base)):
        p = os.path.join(base, name)
        if os.path.isdir(p):
            print(f"CONT {ps_size(p)} {p}", flush=True)
        else:
            try:
                print(f"CONT FILE {os.path.getsize(p)} {p}", flush=True)
            except Exception:
                pass
except Exception as e:
    print("err", e, flush=True)

print("=== biggest files under Containers (top 20) ===", flush=True)
big = []
for root, dirs, files in os.walk(base):
    for f in files:
        fp = os.path.join(root, f)
        try:
            s = os.path.getsize(fp)
            if s > 200_000_000:
                big.append((s, fp))
        except Exception:
            pass
big.sort(reverse=True)
for sz, p in big[:20]:
    print(f"CONTFILE {sz} {p}", flush=True)
print(f"CONTFILE COUNT>200MB {len(big)}", flush=True)
print("P3C DONE", flush=True)
