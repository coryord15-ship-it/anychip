# firecut-hunt3.py -- deeper, still scoped: live processes in full,
# Prefetch traces, and the two folders where per-user apps live.
import os
import subprocess


def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as e:
        return f"<failed: {e}>"


print("=== ALL python / pythonw / node PROCESSES, FULL COMMAND LINES ===",
      flush=True)
print(run(["powershell", "-NoProfile", "-Command",
           "Get-CimInstance Win32_Process | "
           "Where-Object {$_.Name -match 'python|node|electron'} | "
           "ForEach-Object { '{0} | {1} | {2}' -f $_.ProcessId, "
           "$_.Name, $_.CommandLine }"], timeout=60), flush=True)

print("\n=== PROCESSES RUNNING FROM YourProject OR Dropbox ===",
      flush=True)
print(run(["powershell", "-NoProfile", "-Command",
           "Get-CimInstance Win32_Process | "
           "Where-Object {$_.CommandLine -match 'YourProject|Dropbox'} | "
           "ForEach-Object { '{0} | {1} | {2}' -f $_.ProcessId, "
           "$_.Name, $_.CommandLine }"], timeout=60), flush=True)

print("\n=== PREFETCH ENTRIES MATCHING 'FIRE' ===", flush=True)
pf = r"C:\Windows\Prefetch"
try:
    found = [e for e in os.listdir(pf) if "FIRE" in e.upper()]
    print("\n".join(found) if found else "(none / no access)",
          flush=True)
except OSError as e:
    print(f"<prefetch unreadable: {e}>", flush=True)

print("\n=== 'fire' NAMES, DEPTH 2, IN APP ROOTS ===", flush=True)
roots = [r"~\AppData\Local\Programs",
         r"~\AppData\Local",
         r"D:\YourProject",
         r"C:\Program Files", r"C:\Program Files (x86)"]
for root in roots:
    if not os.path.isdir(root):
        continue
    try:
        level1 = sorted(os.listdir(root))
    except OSError:
        continue
    for e1 in level1:
        if "fire" in e1.lower():
            print(f"   {os.path.join(root, e1)}", flush=True)
        p1 = os.path.join(root, e1)
        if os.path.isdir(p1):
            try:
                for e2 in sorted(os.listdir(p1)):
                    if "fire" in e2.lower():
                        print(f"   {os.path.join(p1, e2)}", flush=True)
            except OSError:
                pass

print("\n=== AppData\\Local\\Programs FULL LISTING ===", flush=True)
p = r"~\AppData\Local\Programs"
try:
    print("\n".join(sorted(os.listdir(p))), flush=True)
except OSError as e:
    print(f"<{e}>", flush=True)

print("\nHUNT3 DONE", flush=True)
