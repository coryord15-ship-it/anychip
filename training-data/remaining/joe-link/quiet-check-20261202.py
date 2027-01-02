import subprocess, json

out = {}

def run_ps(ps, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                       capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "").strip(), (r.stderr or "").strip()

# 1) Last boot time -- decisive: if it is ~17:5x today, the machine rebooted in the window
try:
    s, e = run_ps("(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('yyyy-MM-dd HH:mm:ss')")
    out["last_boot_up_time"] = s
    if e:
        out["boot_stderr"] = e[:300]
except Exception as ex:
    out["last_boot_up_time"] = "ERROR: " + str(ex)

# 2) Now + uptime cross-check
try:
    s, e = run_ps("Get-Date -Format 'yyyy-MM-dd HH:mm:ss'")
    out["pc_now"] = s
except Exception as ex:
    out["pc_now"] = "ERROR: " + str(ex)

# 3) System log events in the quiet window 17:40-18:05 local, key IDs only:
#    41 Kernel-Power unexpected shutdown, 42 sleep, 1074 shutdown/restart initiated,
#    6005/6006/6008 event log start/stop/unexpected, 1001 bugcheck,
#    12/13 Kernel-General OS start/shutdown, 1 Power-Troubleshooter (wake from sleep),
#    109 Kernel-Power shutdown transition, 506/507 standby enter/exit
ps = (
    "$start = [datetime]'2026-12-02T17:40:00'; $end = [datetime]'2026-12-02T18:05:00'; "
    "$ids = 41,42,1074,6005,6006,6008,1001,12,13,1,109,506,507; "
    "$e = Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=$start; EndTime=$end} -ErrorAction SilentlyContinue "
    "| Where-Object { $ids -contains $_.Id }; "
    "foreach ($x in $e) { Write-Output ('TIME: ' + $x.TimeCreated.ToString('HH:mm:ss') + ' ID: ' + $x.Id + ' SRC: ' + $x.ProviderName); "
    "$m = $x.Message; if ($m) { Write-Output ($m.Substring(0, [Math]::Min(300, $m.Length))) }; Write-Output '---' }"
)
try:
    s, e = run_ps(ps)
    out["window_events"] = s[:4000] if s else "(none)"
    if e:
        out["window_stderr"] = e[:300]
except Exception as ex:
    out["window_events"] = "ERROR: " + str(ex)

# 4) Any bugcheck today at all (in case the crash sits just outside the window)
ps2 = (
    "$start = [datetime]'2026-12-02T00:00:00'; "
    "$e = Get-WinEvent -FilterHashtable @{LogName='System'; Id=1001; StartTime=$start} -MaxEvents 3 -ErrorAction SilentlyContinue; "
    "foreach ($x in $e) { Write-Output ('TIME: ' + $x.TimeCreated.ToString('HH:mm:ss')); Write-Output $x.Message; Write-Output '---' }"
)
try:
    s, e = run_ps(ps2)
    out["bugchecks_today"] = s[:2000] if s else "(none)"
except Exception as ex:
    out["bugchecks_today"] = "ERROR: " + str(ex)

print(json.dumps(out, indent=1))
