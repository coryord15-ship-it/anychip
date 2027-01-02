# firecut-hunt5.py -- the two reads that crashed or never ran:
# firecut.log recency + last lines (utf-8 safe), the full task
# action scan, and StartupApproved (Windows' own startup ledger).
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

log = r"D:\YourProject\Firecut\firecut.log"
print("=== firecut.log recency ===", flush=True)
try:
    st = os.stat(log)
    print(f"size {st.st_size} bytes, last modified "
          f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st.st_mtime))}",
          flush=True)
    with open(log, "rb") as f:
        if st.st_size > 6000:
            f.seek(st.st_size - 6000)
        tail = f.read().decode("utf-8", "replace")
    print("--- last lines ---", flush=True)
    print("\n".join(tail.splitlines()[-30:]), flush=True)
except OSError as e:
    print(f"<{e}>", flush=True)


def run(cmd, timeout=90):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as e:
        return f"<failed: {e}>"


print("\n=== ALL TASK ACTIONS -> YourProject / Firecut / .bat / python ===",
      flush=True)
out = run(["powershell", "-NoProfile", "-Command",
           "Get-ScheduledTask | ForEach-Object { $t = $_; "
           "foreach ($a in $t.Actions) { "
           "'{0}{1} || {2} {3}' -f $t.TaskPath, $t.TaskName, "
           "$a.Execute, $a.Arguments } }"])
found = False
for ln in out.splitlines():
    low = ln.lower()
    if "yourproject" in low or "firecut" in low or ".bat" in low \
            or "python" in low:
        print("   " + ln, flush=True)
        found = True
if not found:
    print("   (no task action points at any of those)", flush=True)

print("\n=== StartupApproved (Windows startup ledger) ===", flush=True)
for key in [
        r"HKCU\Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run",
        r"HKCU\Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder",
        r"HKLM\Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run",
        r"HKLM\Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run32"]:
    out = run(["reg", "query", key])
    print(f"-- {key}\n{out}\n", flush=True)

print("HUNT5 DONE", flush=True)
