import os, json, subprocess, time, urllib.request

EXE = r"~\AppData\Local\Unsloth Studio (Desktop)\unsloth-studio.exe"
out = {"notes": []}

def ps_json(script):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=60)
    txt = (r.stdout or "").strip()
    if not txt:
        return []
    data = json.loads(txt)
    return data if isinstance(data, list) else [data]

def desktop_procs():
    # Processes whose executable is EXACTLY the Studio desktop app
    script = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.ExecutablePath -eq '" + EXE.replace("'", "''") + "' } | "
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

out["exe_exists"] = os.path.isfile(EXE)

# 1) Close the desktop shell if it is still running (its backend is already
#    down, so a clean restart means closing the shell too)
running = desktop_procs()
out["found_running"] = [p.get("ProcessId") for p in running]
for p in running:
    taskkill(p["ProcessId"])
time.sleep(6)
for p in desktop_procs():
    pid = p["ProcessId"]
    if alive(pid):
        taskkill(pid, force=True)
        out.setdefault("killed_forced", []).append(pid)
time.sleep(2)
out["remaining"] = [p.get("ProcessId") for p in desktop_procs()]

# 2) Relaunch via WMI (detached from this job) if the close fully took
if not out["remaining"] and out["exe_exists"]:
    launch = (
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
        "-Arguments @{ CommandLine = '\"%s\"' }; $r.ProcessId" % EXE)
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive",
                            "-Command", launch],
                           capture_output=True, text=True, timeout=60)
        out["relaunch_pid"] = (r.stdout or "").strip()[-12:]
    except Exception as ex:
        out["notes"].append("relaunch error: " + str(ex)[:150])
else:
    out["notes"].append("relaunch skipped (remaining=%s, exe_exists=%s)"
                        % (out["remaining"], out["exe_exists"]))

# 3) Wait for the API on loopback, then read the :8888 bind line
models = None
for _ in range(36):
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
