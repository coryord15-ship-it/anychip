import json, subprocess, time

def ps(script, timeout=60):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "").strip(), (r.stderr or "").strip()

out = {}

def count(name):
    s, _ = ps(f"@(Get-Process -Name '{name}' -ErrorAction SilentlyContinue).Count")
    return int(s) if s.isdigit() else -1

def close(name):
    before = count(name)
    if before <= 0:
        return {"before": max(before, 0), "method": "not running", "after": max(before, 0)}
    ps(f"Get-Process -Name '{name}' -ErrorAction SilentlyContinue | "
       "ForEach-Object { try { $_.CloseMainWindow() | Out-Null } catch { } }")
    time.sleep(3)
    left = count(name)
    method = "CloseMainWindow"
    if left > 0:
        ps(f"taskkill /IM {name}.exe /T")
        time.sleep(2)
        left = count(name)
        method = "CloseMainWindow + taskkill"
    if left > 0:
        ps(f"taskkill /IM {name}.exe /T /F")
        time.sleep(2)
        left = count(name)
        method = "CloseMainWindow + taskkill /F"
    return {"before": before, "method": method, "after": left}

out["DiscordPTB"] = close("DiscordPTB")
out["Discord"] = {"count_now": count("Discord")}
out["Firefox"] = {"count_now": count("firefox")}
out["ChatGPT"] = {"count_now": count("ChatGPT")}
out["Gemini"] = {"count_now": count("Gemini") + count("GeminiAppLauncher")}

# Discord-family updater processes by path (Discord + DiscordPTB folders)
s, _ = ps("$roots = @((Join-Path $env:LOCALAPPDATA 'Discord'), (Join-Path $env:LOCALAPPDATA 'DiscordPTB')); "
          "@(Get-Process -Name Update -ErrorAction SilentlyContinue | Where-Object { "
          "$p = $_.Path; $p -and ($roots | Where-Object { $p.StartsWith($_) }) }).Count")
out["DiscordUpdate_by_path"] = int(s) if s.isdigit() else s

# Windows 'restartable apps' sign-in option (read-only) — explains apps reopening with no autostart entry
s, _ = ps("(Get-ItemProperty -Path 'HKCU:\\Software\\Microsoft\\Windows NT\\CurrentVersion\\Winlogon' "
          "-Name RestartApps -ErrorAction SilentlyContinue).RestartApps")
out["RestartApps_setting"] = s if s else "(not set)"

print(json.dumps(out, indent=1))
