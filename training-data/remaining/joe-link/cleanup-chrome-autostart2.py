import csv
import io
import json
import subprocess
import winreg

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
PREFIX = "GoogleChromeAutoLaunch"
result = {}

# ---------- 1. Enumerate the Run key; find Chrome autolaunch entries ----------
all_values = {}
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
    i = 0
    while True:
        try:
            name, val, _typ = winreg.EnumValue(k, i)
        except OSError:
            break
        all_values[name] = val
        i += 1

matches = {n: v for n, v in all_values.items()
           if n.lower().startswith(PREFIX.lower())}
result["chrome_autolaunch_entries_found"] = matches
result["all_run_value_names"] = sorted(all_values.keys())

# ---------- 2. Delete exactly the matched value(s) — prefix is Chrome-only ----------
deleted = []
if matches:
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0,
                        winreg.KEY_SET_VALUE) as k:
        for name in matches:
            winreg.DeleteValue(k, name)
            deleted.append(name)
result["deleted"] = deleted

# ---------- 3. Verify: matched names absent on re-read, chrome.exe still 0 ----------
after = {}
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
    for name in matches:
        try:
            winreg.QueryValueEx(k, name)
            after[name] = "STILL PRESENT"
        except FileNotFoundError:
            after[name] = "absent"
result["run_values_after"] = after

out = subprocess.run(
    ["tasklist", "/FO", "CSV", "/NH"],
    capture_output=True, text=True, timeout=60).stdout
chrome_count = 0
for row in csv.reader(io.StringIO(out)):
    if row and row[0].strip().lower() == "chrome.exe":
        chrome_count += 1
result["chrome_after_count"] = chrome_count

print(json.dumps(result, indent=1))
