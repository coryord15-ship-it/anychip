import subprocess, json

out = {}

def run_ps(ps, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                       capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "").strip(), (r.stderr or "").strip()

# 1) Last boot time -- settles whether the 3:04 PM drop was a reboot
try:
    s, e = run_ps("(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('yyyy-MM-dd HH:mm:ss')")
    out["last_boot_up_time"] = s
    if e:
        out["boot_stderr"] = e[:300]
except Exception as ex:
    out["last_boot_up_time"] = "ERROR: " + str(ex)

# 2) All TCP listeners with owning process name and path
ps_tcp = (
    "$procs = @{}; Get-Process | ForEach-Object { $procs[$_.Id] = $_ }; "
    "Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Sort-Object LocalPort | ForEach-Object { "
    "$p = $procs[[int]$_.OwningProcess]; "
    "$nm = if ($p) { $p.ProcessName } else { '?' }; "
    "$pt = if ($p) { try { $p.Path } catch { '' } } else { '' }; "
    "Write-Output ($_.LocalAddress + '|' + $_.LocalPort + '|' + $_.OwningProcess + '|' + $nm + '|' + $pt) }"
)
try:
    s, e = run_ps(ps_tcp, timeout=180)
    out["tcp_listeners"] = s if s else "(none)"
    if e:
        out["tcp_stderr"] = e[:300]
except Exception as ex:
    out["tcp_listeners"] = "ERROR: " + str(ex)

# 3) All UDP endpoints with owning process name (no 'listen' state in UDP, list all bound)
ps_udp = (
    "$procs = @{}; Get-Process | ForEach-Object { $procs[$_.Id] = $_ }; "
    "Get-NetUDPEndpoint -ErrorAction SilentlyContinue | Sort-Object LocalPort | ForEach-Object { "
    "$p = $procs[[int]$_.OwningProcess]; "
    "$nm = if ($p) { $p.ProcessName } else { '?' }; "
    "Write-Output ($_.LocalAddress + '|' + $_.LocalPort + '|' + $_.OwningProcess + '|' + $nm) }"
)
try:
    s, e = run_ps(ps_udp, timeout=180)
    out["udp_endpoints"] = s if s else "(none)"
    if e:
        out["udp_stderr"] = e[:300]
except Exception as ex:
    out["udp_endpoints"] = "ERROR: " + str(ex)

# 4) AI-app processes of interest, running or not
ps_apps = (
    "Get-Process -ErrorAction SilentlyContinue | "
    "Where-Object { $_.ProcessName -match 'unsloth|lmstudio|lm studio|llama|ollama|python|node|comfy' } | "
    "ForEach-Object { $pt = try { $_.Path } catch { '' }; Write-Output ($_.ProcessName + '|' + $_.Id + '|' + $pt) }"
)
try:
    s, e = run_ps(ps_apps)
    out["ai_processes"] = s if s else "(none running)"
    if e:
        out["apps_stderr"] = e[:300]
except Exception as ex:
    out["ai_processes"] = "ERROR: " + str(ex)

print(json.dumps(out, indent=1))
