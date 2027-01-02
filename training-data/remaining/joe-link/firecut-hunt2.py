# firecut-hunt2.py -- FULL autostart dump, no keyword filter.
# Joe reads the whole list and spots the culprit himself.
import os
import subprocess


def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as e:
        return f"<failed: {e}>"


print("=== ALL RUN / RUNONCE VALUES ===", flush=True)
for key in [
        r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run",
        r"HKCU\Software\Microsoft\Windows\CurrentVersion\RunOnce",
        r"HKLM\Software\Microsoft\Windows\CurrentVersion\Run",
        r"HKLM\Software\Microsoft\Windows\CurrentVersion\RunOnce",
        r"HKLM\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Run"]:
    out = run(["reg", "query", key])
    print(f"-- {key}\n{out}\n", flush=True)

print("=== WINLOGON RESTART-APPS SETTING ===", flush=True)
print(run(["reg", "query",
           r"HKCU\Software\Microsoft\Windows NT\CurrentVersion\Winlogon",
           "/v", "RestartApps"]), flush=True)

print("\n=== STARTUP FOLDERS (all items) ===", flush=True)
print(run(["powershell", "-NoProfile", "-Command",
           "Get-ChildItem -Recurse "
           "'$env:APPDATA\\Microsoft\\Windows\\Start Menu\\Programs\\Startup',"
           "'C:\\ProgramData\\Microsoft\\Windows\\Start Menu\\Programs\\StartUp' "
           "-ErrorAction SilentlyContinue | "
           "Select-Object -ExpandProperty FullName"]), flush=True)

print("\n=== ALL SCHEDULED TASKS: name | state | action ===",
      flush=True)
print(run(["powershell", "-NoProfile", "-Command",
           "Get-ScheduledTask | Where-Object {$_.TaskPath -notlike "
           "'\\Microsoft\\*'} | ForEach-Object { $t = $_; "
           "$a = ($t.Actions | ForEach-Object { "
           "'{0} {1}' -f $_.Execute, $_.Arguments }) -join '; '; "
           "$tr = ($t.Triggers | ForEach-Object { $_.CimClass.CimClassName }) "
           "-join ','; "
           "'{0}{1} | {2} | {3} | trig: {4}' -f $t.TaskPath, $t.TaskName, "
           "$t.State, $a, $tr }"], timeout=90), flush=True)

print("\n=== AUTO-START SERVICES (non-Windows paths) ===", flush=True)
print(run(["powershell", "-NoProfile", "-Command",
           "Get-CimInstance Win32_Service | "
           "Where-Object {$_.StartMode -eq 'Auto' -and "
           "$_.PathName -notlike '*\\WINDOWS\\*'} | "
           "ForEach-Object { '{0} | {1} | {2}' -f $_.Name, $_.State, "
           "$_.PathName }"], timeout=60), flush=True)

print("\n=== FILES WITH 'fire' IN THE NAME (scoped roots) ===",
      flush=True)
roots = [r"D:\\", os.path.expandvars(r"%USERPROFILE%"),
         r"D:\Dropbox\Dropbox"]
for root in roots:
    if not os.path.isdir(root):
        continue
    try:
        for entry in sorted(os.listdir(root)):
            if "fire" in entry.lower():
                print(f"   {os.path.join(root, entry)}", flush=True)
    except OSError as e:
        print(f"   <{root}: {e}>", flush=True)

print("\nHUNT2 DONE", flush=True)
