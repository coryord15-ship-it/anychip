import csv
import io
import json
import subprocess
import time
import winreg

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
TARGET_VALUES = ["DiscordPTB", "Gemini"]
result = {}

# ---------- 1. Record the two Run values verbatim BEFORE deleting ----------
recorded = {}
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
    for name in TARGET_VALUES:
        try:
            val, _typ = winreg.QueryValueEx(k, name)
            recorded[name] = val
        except FileNotFoundError:
            recorded[name] = None
result["run_values_before"] = recorded

# ---------- helpers: process enumeration / termination ----------
def list_procs():
    out = subprocess.run(
        ["tasklist", "/FO", "CSV", "/NH"],
        capture_output=True, text=True, timeout=60).stdout
    procs = []
    for row in csv.reader(io.StringIO(out)):
        if len(row) >= 2:
            try:
                procs.append((row[0], int(row[1])))
            except ValueError:
                pass
    return procs

def matching(procs, needle):
    return [(n, p) for (n, p) in procs if needle in n.lower()]

def kill_pids(pids, force):
    for pid in pids:
        args = ["taskkill", "/PID", str(pid)]
        if force:
            args.append("/F")
        subprocess.run(args, capture_output=True, text=True, timeout=60)

# ---------- 2. Close Gemini: graceful first, then /F ----------
gem_before = matching(list_procs(), "gemini")
result["gemini_before"] = [{"name": n, "pid": p} for n, p in gem_before]
if gem_before:
    kill_pids([p for _, p in gem_before], force=False)
    time.sleep(3)
    gem_mid = matching(list_procs(), "gemini")
    if gem_mid:
        kill_pids([p for _, p in gem_mid], force=True)
        time.sleep(2)
result["gemini_closed_count"] = len(gem_before)

# ---------- 3. Delete exactly the two Run values ----------
deleted = {}
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0,
                    winreg.KEY_SET_VALUE) as k:
    for name in TARGET_VALUES:
        if recorded.get(name) is not None:
            winreg.DeleteValue(k, name)
            deleted[name] = True
        else:
            deleted[name] = False  # was not present, nothing to delete
result["deleted"] = deleted

# ---------- 4. Verify ----------
verify = {}
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
    for name in TARGET_VALUES:
        try:
            winreg.QueryValueEx(k, name)
            verify[name] = "STILL PRESENT"
        except FileNotFoundError:
            verify[name] = "absent"
result["run_values_after"] = verify

procs = list_procs()
result["gemini_after_count"] = len(matching(procs, "gemini"))
result["discord_after_count"] = len(matching(procs, "discord"))

print(json.dumps(result, indent=1))
