# firecut-hunt4.py -- read the Firecut folder's own evidence:
# launcher, config, log head/tail, full listing; scan ALL task
# actions for anything pointing at YourProject or a .bat.
import os
import subprocess

FC = r"D:\YourProject\Firecut"


def show(path, limit=3000):
    try:
        with open(path, "r", errors="replace") as f:
            data = f.read()
        print(data[:limit], flush=True)
        if len(data) > limit:
            print(f"... [{len(data)} bytes total]", flush=True)
    except OSError as e:
        print(f"<{e}>", flush=True)


print("=== FIRECUT FOLDER LISTING ===", flush=True)
for dirpath, dirnames, filenames in os.walk(FC):
    depth = dirpath[len(FC):].count(os.sep)
    if depth > 2:
        dirnames[:] = []
        continue
    for name in sorted(filenames):
        p = os.path.join(dirpath, name)
        try:
            st = os.stat(p)
            print(f"   {p}  ({st.st_size} bytes, mtime "
                  f"{st.st_mtime:.0f})", flush=True)
        except OSError:
            print(f"   {p}", flush=True)

print("\n=== START-FIRECUT.bat ===", flush=True)
show(os.path.join(FC, "START-FIRECUT.bat"))

print("\n=== firecut.config.json ===", flush=True)
show(os.path.join(FC, "firecut.config.json"))

log = os.path.join(FC, "firecut.log")
print("\n=== firecut.log HEAD (first 2500 chars) ===", flush=True)
try:
    with open(log, "r", errors="replace") as f:
        print(f.read(2500), flush=True)
except OSError as e:
    print(f"<{e}>", flush=True)
print("\n=== firecut.log TAIL (last 4000 chars) ===", flush=True)
try:
    size = os.path.getsize(log)
    with open(log, "rb") as f:
        if size > 4000:
            f.seek(size - 4000)
        print(f.read().decode("utf-8", "replace"), flush=True)
except OSError as e:
    print(f"<{e}>", flush=True)


def run(cmd, timeout=90):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as e:
        return f"<failed: {e}>"


print("\n=== ALL TASK ACTIONS POINTING AT YourProject / .bat / python ===",
      flush=True)
out = run(["powershell", "-NoProfile", "-Command",
           "Get-ScheduledTask | ForEach-Object { $t = $_; "
           "foreach ($a in $t.Actions) { "
           "'{0}{1} || {2} {3}' -f $t.TaskPath, $t.TaskName, "
           "$a.Execute, $a.Arguments } }"])
for ln in out.splitlines():
    low = ln.lower()
    if "yourproject" in low or ".bat" in low or "python" in low:
        print("   " + ln, flush=True)

print("\nHUNT4 DONE", flush=True)
