import csv
import io
import json
import subprocess
import winreg

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
TARGET = "GoogleChromeAutoLaunch"
result = {}

# ---------- 1. Record the Run value verbatim BEFORE deleting ----------
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
    try:
        val, _typ = winreg.QueryValueEx(k, TARGET)
        recorded = val
    except FileNotFoundError:
        recorded = None
result["run_value_before"] = recorded

# ---------- 2. Delete exactly that one value ----------
deleted = False
if recorded is not None:
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0,
                        winreg.KEY_SET_VALUE) as k:
        winreg.DeleteValue(k, TARGET)
        deleted = True
result["deleted"] = deleted

# ---------- 3. Verify: value absent on re-read, chrome.exe still 0 ----------
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
    try:
        winreg.QueryValueEx(k, TARGET)
        result["run_value_after"] = "STILL PRESENT"
    except FileNotFoundError:
        result["run_value_after"] = "absent"

out = subprocess.run(
    ["tasklist", "/FO", "CSV", "/NH"],
    capture_output=True, text=True, timeout=60).stdout
chrome_count = 0
for row in csv.reader(io.StringIO(out)):
    if row and row[0].strip().lower() == "chrome.exe":
        chrome_count += 1
result["chrome_after_count"] = chrome_count

print(json.dumps(result, indent=1))
