# phase0-audit.py -- Joe Link v2, Phase 0 read-only audit.
# Reads crash configuration, recent crash/shutdown events, dump file
# inventory, AC power timeouts, and Tailscale unattended mode.
# READ-ONLY: no writes, no config changes, no process control.
# Prints exactly one JSON object and exits 0 even if probes fail.

import glob
import json
import os
import subprocess
import sys
import time


def run(cmd, timeout=120):
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=timeout)
    return (r.stdout or ""), (r.stderr or "")


def ps(script, timeout=120):
    out, err = run(["powershell", "-NoProfile", "-Command", script],
                   timeout=timeout)
    return out.strip(), err.strip()


report = {"audit": "phase0", "python": sys.version.split()[0]}

# --- 1) CrashControl registry -------------------------------------------
try:
    import winreg
    key = winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Control\CrashControl")
    cc = {}
    for name in ("AutoReboot", "CrashDumpEnabled", "DumpFile",
                 "MinidumpDir", "LogEvent", "Overwrite",
                 "AlwaysKeepMemoryDump", "DisplayParameters"):
        try:
            val, _ = winreg.QueryValueEx(key, name)
            cc[name] = val
        except FileNotFoundError:
            cc[name] = None
    winreg.CloseKey(key)
    report["crash_control"] = cc
except Exception as e:
    report["crash_control"] = "ERROR: %s" % e

# --- 2) Pagefile configuration ------------------------------------------
try:
    import winreg
    key = winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Control\Session Manager"
        r"\Memory Management")
    pf = {}
    for name in ("PagingFiles", "ExistingPageFiles"):
        try:
            val, _ = winreg.QueryValueEx(key, name)
            pf[name] = val
        except FileNotFoundError:
            pf[name] = None
    winreg.CloseKey(key)
    report["pagefiles"] = pf
except Exception as e:
    report["pagefiles"] = "ERROR: %s" % e

# --- 3) Crash / shutdown / boot events, last 7 days ---------------------
EVENT_PS = (
    "$ids = 1001,41,6008,1074,12,13; "
    "$e = Get-WinEvent -FilterHashtable @{LogName='System'; Id=$ids; "
    "StartTime=(Get-Date).AddDays(-7)} -ErrorAction SilentlyContinue; "
    "foreach ($x in $e) { "
    "Write-Output ('ID=' + $x.Id); "
    "Write-Output ('TIME=' + $x.TimeCreated.ToString('o')); "
    "Write-Output ('PROVIDER=' + $x.ProviderName); "
    "$m = $x.Message; "
    "if ($m) { if ($m.Length -gt 1200) { $m = $m.Substring(0,1200) }; "
    "Write-Output ('MSG=' + $m) }; "
    "Write-Output '===END===' }"
)
try:
    out, err = ps(EVENT_PS, timeout=180)
    events = []
    cur = {}
    for line in out.splitlines():
        if line == "===END===":
            if cur:
                events.append(cur)
            cur = {}
        elif line.startswith("ID="):
            cur["id"] = line[3:]
        elif line.startswith("TIME="):
            cur["time"] = line[5:]
        elif line.startswith("PROVIDER="):
            cur["provider"] = line[9:]
        elif line.startswith("MSG="):
            cur["message"] = line[4:]
        elif "message" in cur:
            cur["message"] += "\n" + line
    if cur:
        events.append(cur)
    # Keep the newest few per event id.
    kept = []
    counts = {}
    for ev in events:
        k = ev.get("id", "?")
        counts[k] = counts.get(k, 0) + 1
        if counts[k] <= 3:
            kept.append(ev)
    report["events"] = kept
    if err:
        report["events_stderr"] = err[:400]
except Exception as e:
    report["events"] = "ERROR: %s" % e

# --- 4) Dump file inventory ----------------------------------------------
def inv(patterns):
    rows = []
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            try:
                st = os.stat(p)
                rows.append({
                    "path": p,
                    "size": st.st_size,
                    "mtime": time.strftime(
                        "%Y-%m-%dT%H:%M:%S",
                        time.localtime(st.st_mtime)),
                })
            except Exception:
                pass
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    return rows

try:
    report["dumps"] = {
        "memory_dmp": inv([r"C:\Windows\MEMORY.DMP"]),
        "minidump": inv([r"C:\Windows\Minidump\*.dmp"]),
        "live_kernel": inv([r"C:\Windows\LiveKernelReports\**\*.dmp"]),
    }
except Exception as e:
    report["dumps"] = "ERROR: %s" % e

# --- 5) Active power plan + AC sleep/hibernate timeouts ------------------
try:
    out, _ = run(["powercfg", "/getactivescheme"], timeout=60)
    report["power_scheme"] = out.strip()[:300]
except Exception as e:
    report["power_scheme"] = "ERROR: %s" % e

for label, setting in (("standby", "STANDBYIDLE"),
                       ("hibernate", "HIBERNATEIDLE")):
    try:
        out, _ = run(["powercfg", "/query", "SCHEME_CURRENT",
                      "SUB_SLEEP", setting], timeout=60)
        ac = None
        for line in out.splitlines():
            if "AC Power Setting Index" in line or \
               "Current AC" in line:
                ac = line.strip()
        report["power_" + label] = {
            "ac_index_line": ac,
            "raw_tail": out.strip()[-400:],
        }
    except Exception as e:
        report["power_" + label] = "ERROR: %s" % e

# --- 6) Tailscale: version + unattended mode ------------------------------
ts_exe = None
for cand in (r"C:\Program Files\Tailscale\tailscale.exe",
             r"C:\Program Files (x86)\Tailscale\tailscale.exe"):
    if os.path.exists(cand):
        ts_exe = cand
        break
if ts_exe is None:
    report["tailscale"] = "tailscale.exe not found in Program Files"
else:
    ts = {}
    try:
        out, _ = run([ts_exe, "version"], timeout=60)
        ts["version"] = out.strip().splitlines()[0] if out.strip() \
            else ""
    except Exception as e:
        ts["version"] = "ERROR: %s" % e
    try:
        out, _ = run([ts_exe, "debug", "prefs"], timeout=60)
        prefs = json.loads(out)
        ts["run_unattended"] = prefs.get("RunUnattended")
        ts["want_running"] = prefs.get("WantRunning")
        ts["logged_out"] = prefs.get("LoggedOut")
    except Exception as e:
        ts["prefs"] = "ERROR: %s" % e
    try:
        out, _ = run([ts_exe, "status", "--json"], timeout=60)
        st = json.loads(out)
        selfn = st.get("Self") or {}
        ts["self_online"] = selfn.get("Online")
        ts["backend_state"] = st.get("BackendState")
    except Exception as e:
        ts["status"] = "ERROR: %s" % e
    report["tailscale"] = ts

# --- 7) Boot time ----------------------------------------------------------
try:
    out, _ = ps(
        "(Get-CimInstance Win32_OperatingSystem).LastBootUpTime"
        ".ToString('o')", timeout=60)
    report["last_boot"] = out
except Exception as e:
    report["last_boot"] = "ERROR: %s" % e

try:
    out, _ = ps("Get-Date -Format o", timeout=60)
    report["pc_time_now"] = out
except Exception as e:
    report["pc_time_now"] = "ERROR: %s" % e

print(json.dumps(report, indent=1, default=str))
