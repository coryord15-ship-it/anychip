import json, os, subprocess, time

def ps(script, timeout=120):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "").strip(), (r.stderr or "").strip()

out = {}

# 1) Boot time
s, e = ps("(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('yyyy-MM-dd HH:mm:ss')")
out["last_boot"] = s or ("ERR: " + e)

# 2) Close named apps gracefully, then taskkill what won't close
targets = {
    "Discord": "Discord",
    "Firefox": "firefox",
    "ChatGPT": "ChatGPT",
}
close_report = {}
for label, proc in targets.items():
    s, _ = ps(f"@(Get-Process -Name '{proc}' -ErrorAction SilentlyContinue).Count")
    try:
        before = int(s) if s else 0
    except ValueError:
        before = 0
    if before == 0:
        close_report[label] = {"before": 0, "method": "not running", "after": 0}
        continue
    # Graceful: CloseMainWindow on every instance
    ps(f"Get-Process -Name '{proc}' -ErrorAction SilentlyContinue | "
       f"ForEach-Object {{ try {{ $_.CloseMainWindow() | Out-Null }} catch {{ }} }}")
    time.sleep(3)
    s, _ = ps(f"@(Get-Process -Name '{proc}' -ErrorAction SilentlyContinue).Count")
    left = int(s) if s.isdigit() else 0
    method = "CloseMainWindow"
    if left > 0:
        ps(f"taskkill /IM {proc}.exe /T")
        time.sleep(2)
        s, _ = ps(f"@(Get-Process -Name '{proc}' -ErrorAction SilentlyContinue).Count")
        left = int(s) if s.isdigit() else 0
        method = "CloseMainWindow + taskkill"
    if left > 0:
        ps(f"taskkill /IM {proc}.exe /T /F")
        time.sleep(2)
        s, _ = ps(f"@(Get-Process -Name '{proc}' -ErrorAction SilentlyContinue).Count")
        left = int(s) if s.isdigit() else 0
        method = "CloseMainWindow + taskkill /F"
    close_report[label] = {"before": before, "method": method, "after": left}

# Discord's updater lives under %LOCALAPPDATA%\Discord as Update.exe — check leftovers by path
s, _ = ps("$d = Join-Path $env:LOCALAPPDATA 'Discord'; "
          "@(Get-Process -Name Update -ErrorAction SilentlyContinue | "
          "Where-Object { $_.Path -and $_.Path.StartsWith($d) }).Count")
close_report["DiscordUpdate"] = {"running_by_path": int(s) if s.isdigit() else s}
out["closed"] = close_report

# 3) Startup inventory (names + targets only, nothing changed)
inv = {}

def folder_entries(path):
    items = []
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            target = ""
            if name.lower().endswith(".lnk"):
                t, _ = ps("$w = New-Object -ComObject WScript.Shell; "
                          f"$w.CreateShortcut('{full}').TargetPath")
                target = t
            items.append({"name": name, "target": target or full})
    return items

inv["startup_user"] = folder_entries(os.path.join(
    os.environ["APPDATA"], "Microsoft", "Windows", "Start Menu", "Programs", "Startup"))
inv["startup_common"] = folder_entries(os.path.join(
    os.environ.get("ProgramData", r"C:\ProgramData"),
    "Microsoft", "Windows", "Start Menu", "Programs", "StartUp"))

for label, root in (("run_hkcu", "HKCU"), ("run_hklm", "HKLM")):
    s, e = ps(f"$p = Get-ItemProperty -Path '{root}:\\Software\\Microsoft\\Windows\\CurrentVersion\\Run' "
              "-ErrorAction SilentlyContinue; "
              "if ($p) { $p.PSObject.Properties | Where-Object { $_.Name -notlike 'PS*' } | "
              "ForEach-Object { $_.Name + ' = ' + $_.Value } }")
    inv[label] = [line for line in s.splitlines() if line.strip()]

s, e = ps("$tasks = Get-ScheduledTask -ErrorAction SilentlyContinue | Where-Object { "
          "$_.Triggers | Where-Object { $_.CimClass.CimClassName -eq 'MSFT_TaskLogonTrigger' } }; "
          "$tasks | ForEach-Object { $a = ($_.Actions | ForEach-Object { $_.Execute + ' ' + $_.Arguments }) -join '; '; "
          "$_.TaskPath + $_.TaskName + ' -> ' + $a }", timeout=180)
inv["scheduled_logon"] = [line for line in s.splitlines() if line.strip()] or (["ERR: " + e] if e else [])

out["inventory"] = inv
print(json.dumps(out, indent=1))
