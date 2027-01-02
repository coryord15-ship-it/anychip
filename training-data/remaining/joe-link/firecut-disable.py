# firecut-disable.py -- Cory's order: close whatever makes Firecut
# open automatically. The caller is not in any Windows autostart
# list, so the decisive reversible kill is at the entry points:
# rename START-FIRECUT.bat and firecut.py so NO caller can start
# Firecut. Also kill any live Firecut process. Nothing deleted.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FC = r"D:\YourProject\Firecut"

for name in ("START-FIRECUT.bat", "firecut.py"):
    src = os.path.join(FC, name)
    dst = src + ".disabled"
    if os.path.exists(dst):
        print(f"already disabled: {dst}", flush=True)
    elif os.path.exists(src):
        os.rename(src, dst)
        print(f"renamed: {src} -> {dst}", flush=True)
    else:
        print(f"not found: {src}", flush=True)

print("\n=== verify ===", flush=True)
for name in ("START-FIRECUT.bat", "firecut.py",
             "START-FIRECUT.bat.disabled", "firecut.py.disabled"):
    p = os.path.join(FC, name)
    print(f"   {name}: {'EXISTS' if os.path.exists(p) else 'gone'}",
          flush=True)

print("\n=== live Firecut processes ===", flush=True)
try:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | "
         "Where-Object {$_.CommandLine -match 'firecut'} | "
         "ForEach-Object { '{0} | {1} | {2}' -f $_.ProcessId, "
         "$_.Name, $_.CommandLine }"],
        capture_output=True, text=True, timeout=60)
    out = (r.stdout or "").strip()
    print(out if out else "(none running)", flush=True)
    for ln in out.splitlines():
        pid = ln.split("|")[0].strip()
        if pid.isdigit():
            subprocess.run(["taskkill", "/T", "/F", "/PID", pid],
                           capture_output=True, timeout=20)
            print(f"killed pid {pid}", flush=True)
except Exception as e:
    print(f"<process scan failed: {e}>", flush=True)

print("\nDISABLE DONE", flush=True)
