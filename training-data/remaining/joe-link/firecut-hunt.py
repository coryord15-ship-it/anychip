# firecut-hunt.py -- enumerate everything that could auto-start
# Firecut on Cory's PC. READ-ONLY: reports, disables nothing.
import subprocess

KEYWORDS = ("firecut", "fire_cut", "clip", "watcher", "restarter")


def run(cmd, timeout=40):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"<failed: {e}>"


def hits(text):
    return [ln for ln in text.splitlines()
            if any(k in ln.lower() for k in KEYWORDS)]


print("=== PROCESSES (name or command line matches) ===", flush=True)
ps = run(["powershell", "-NoProfile", "-Command",
          "Get-CimInstance Win32_Process | "
          "Select-Object ProcessId, Name, CommandLine | "
          "Format-List"], timeout=60)
block = []
for ln in ps.splitlines():
    block.append(ln)
    if ln.strip() == "":
        s = "\n".join(block)
        if any(k in s.lower() for k in KEYWORDS):
            print(s, flush=True)
        block = []

print("\n=== REGISTRY RUN KEYS ===", flush=True)
for key in [
        r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run",
        r"HKCU\Software\Microsoft\Windows\CurrentVersion\RunOnce",
        r"HKLM\Software\Microsoft\Windows\CurrentVersion\Run",
        r"HKLM\Software\Microsoft\Windows\CurrentVersion\RunOnce",
        r"HKLM\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Run"]:
    out = run(["reg", "query", key])
    h = hits(out)
    if h:
        print(f"-- {key}", flush=True)
        for ln in h:
            print("   " + ln.strip(), flush=True)

print("\n=== STARTUP FOLDERS ===", flush=True)
out = run(["powershell", "-NoProfile", "-Command",
           "Get-ChildItem -Recurse "
           "'$env:APPDATA\\Microsoft\\Windows\\Start Menu\\Programs\\Startup',"
           "'C:\\ProgramData\\Microsoft\\Windows\\Start Menu\\Programs\\StartUp' "
           "-ErrorAction SilentlyContinue | "
           "Select-Object -ExpandProperty FullName"])
for ln in hits(out):
    print("   " + ln.strip(), flush=True)

print("\n=== SCHEDULED TASKS (any firecut/clip/watch mention) ===",
      flush=True)
out = run(["powershell", "-NoProfile", "-Command",
           "Get-ScheduledTask | ForEach-Object { $t = $_; "
           "$a = ($t.Actions | ForEach-Object { "
           "'{0} {1}' -f $_.Execute, $_.Arguments }) -join '; '; "
           "'{0} | {1} | {2}' -f $t.TaskName, $t.State, $a }"],
          timeout=90)
for ln in hits(out):
    print("   " + ln.strip(), flush=True)

print("\n=== SERVICES ===", flush=True)
out = run(["powershell", "-NoProfile", "-Command",
           "Get-CimInstance Win32_Service | "
           "Select-Object Name, State, StartMode, PathName | "
           "Format-List"], timeout=60)
block = []
for ln in out.splitlines():
    block.append(ln)
    if ln.strip() == "":
        s = "\n".join(block)
        if any(k in s.lower() for k in KEYWORDS):
            print(s, flush=True)
        block = []

print("\nHUNT DONE", flush=True)
