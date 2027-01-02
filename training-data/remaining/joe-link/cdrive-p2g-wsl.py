import subprocess, sys, os

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("=== wsl -l -v ===", flush=True)
try:
    r = subprocess.run(["wsl.exe", "--list", "--verbose"],
                       capture_output=True, timeout=120)
    out = r.stdout.decode("utf-16-le", errors="replace")
    print(out, flush=True)
except Exception as e:
    print("wsl err", repr(e), flush=True)

print("=== Lxss registry BasePaths ===", flush=True)
cmd = ("Get-ChildItem 'HKCU:\\Software\\Microsoft\\Windows\\"
       "CurrentVersion\\Lxss' | ForEach-Object { $p = Get-ItemProperty "
       "$_.PSPath; \"{0}|{1}\" -f $p.DistributionName, $p.BasePath }")
try:
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=120)
    print((r.stdout or "").strip(), flush=True)
    for line in (r.stdout or "").strip().splitlines():
        if "|" in line:
            name, base = line.split("|", 1)
            base = base.strip()
            for cand in ["ext4.vhdx", "rootfs.vhdx"]:
                fp = os.path.join(base, cand)
                if os.path.exists(fp):
                    print(f"WSLVHDX {os.path.getsize(fp)} {fp}",
                          flush=True)
            if os.path.isdir(base):
                tot = 0
                for root, dirs, files in os.walk(base):
                    for f in files:
                        try:
                            tot += os.path.getsize(
                                os.path.join(root, f))
                        except Exception:
                            pass
                print(f"WSLBASE {tot} {base}", flush=True)
except Exception as e:
    print("reg err", repr(e), flush=True)
print("P2G DONE", flush=True)
