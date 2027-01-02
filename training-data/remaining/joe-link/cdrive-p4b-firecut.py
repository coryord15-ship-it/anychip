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

fc = r"D:\YourProject\Firecut"
res = []
try:
    for name in sorted(os.listdir(fc)):
        p = os.path.join(fc, name)
        if os.path.isdir(p):
            sz = ps_size(p)
            res.append((sz if sz is not None else -1, p))
except Exception as e:
    print("err", e, flush=True)
res.sort(reverse=True)
for sz, p in res[:20]:
    print(f"FC {sz} {p}", flush=True)
rest = sum(s for s, _ in res[20:] if s > 0)
print(f"FC REST-SUM {rest} ({max(0, len(res)-20)} more)", flush=True)
print("P4B DONE", flush=True)
