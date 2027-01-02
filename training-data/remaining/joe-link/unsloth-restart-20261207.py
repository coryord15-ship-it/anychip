import os, json, subprocess, time, urllib.request

out = {"killed_graceful": [], "killed_forced": [], "notes": []}
MARK = ".unsloth"  # only processes whose path/cmdline lives under .unsloth

# Self-protection: never kill this job's own process, its parent (the agent
# worker), or any powershell.exe (the enumeration shells match their own
# filter text; Studio never runs as powershell.exe).
SELF_PID = os.getpid()
PARENT_PID = os.getppid()

def is_target(p):
    pid = p.get("ProcessId")
    if pid in (SELF_PID, PARENT_PID):
        return False
    if (p.get("Name") or "").lower() == "powershell.exe":
        return False
    return True

def ps_json(script):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=60)
    txt = (r.stdout or "").strip()
    if not txt:
        return []
    data = json.loads(txt)
    return data if isinstance(data, list) else [data]

def unsloth_procs():
    script = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { ($_.ExecutablePath -like '*\\.unsloth\\*') -or "
        "($_.CommandLine -like '*\\.unsloth\\*') } | "
        "Select-Object ProcessId, Name, ExecutablePath | ConvertTo-Json -Compress")
    try:
        return ps_json(script)
    except Exception as ex:
        out["notes"].append("enum error: " + str(ex)[:150])
        return []

def alive(pid):
    try:
        r = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid],
                           capture_output=True, text=True, timeout=20)
        return str(pid) in (r.stdout or "")
    except Exception:
        return False

def taskkill(pid, force=False):
    args = ["taskkill", "/PID", str(pid)]
    if force:
        args.append("/F")
    try:
        subprocess.run(args, capture_output=True, text=True, timeout=30)
    except Exception as ex:
        out["notes"].append("taskkill %d error: %s" % (pid, str(ex)[:100]))

# 1) Enumerate Studio's processes; remember the desktop app's exe path
procs = [p for p in unsloth_procs() if is_target(p)]
out["found"] = [{"pid": p.get("ProcessId"), "name": p.get("Name")} for p in procs]
desktop_exe = None
for p in procs:
    if (p.get("Name") or "").lower() == "unsloth-studio.exe" and p.get("ExecutablePath"):
        desktop_exe = p["ExecutablePath"]
out["desktop_exe"] = desktop_exe

# 2) Graceful close: desktop app first, then any remaining Studio processes
desktop_pids = [p["ProcessId"] for p in procs
                if (p.get("Name") or "").lower() == "unsloth-studio.exe"]
for pid in desktop_pids:
    taskkill(pid)
    out["killed_graceful"].append(pid)
time.sleep(8)
for p in [q for q in unsloth_procs() if is_target(q)]:
    taskkill(p["ProcessId"])
    out["killed_graceful"].append(p["ProcessId"])
time.sleep(5)
# Force only what is still alive after the graceful pass
for p in [q for q in unsloth_procs() if is_target(q)]:
    pid = p["ProcessId"]
    if alive(pid):
        taskkill(pid, force=True)
        out["killed_forced"].append(pid)
time.sleep(3)
remaining = [p for p in unsloth_procs() if is_target(p)]
out["remaining_after_close"] = [
    {"pid": p.get("ProcessId"), "name": p.get("Name")} for p in remaining]

# 3) Relaunch the desktop app via WMI (fully detached from this job).
#    Skip if the close did not fully take: a second launch would just hand
#    off to the still-running old instance and the flip would not apply.
if remaining:
    out["notes"].append("relaunch skipped: old Studio processes still running")
    desktop_exe = None
if desktop_exe:
    launch = (
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
        "-Arguments @{ CommandLine = '\"%s\"' }; $r.ProcessId" % desktop_exe)
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive",
                            "-Command", launch],
                           capture_output=True, text=True, timeout=60)
        out["relaunch_pid"] = (r.stdout or "").strip()[-12:]
    except Exception as ex:
        out["notes"].append("relaunch error: " + str(ex)[:150])
else:
    out["notes"].append("desktop exe path not found; nothing relaunched")

# 4) Wait for the API to answer on loopback, then read the bind address
models = None
for _ in range(30):
    time.sleep(5)
    try:
        req = urllib.request.Request("http://127.0.0.1:8888/v1/models")
        with urllib.request.urlopen(req, timeout=3) as resp:
            models = resp.read().decode("utf-8", "replace")[:400]
        break
    except Exception:
        continue
out["api_models"] = models

bind = None
try:
    r = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=30)
    for line in (r.stdout or "").splitlines():
        if ":8888" in line and "LISTENING" in line:
            bind = line.strip()
            break
except Exception as ex:
    out["notes"].append("netstat error: " + str(ex)[:100])
out["bind_line"] = bind

print(json.dumps(out, indent=1))
