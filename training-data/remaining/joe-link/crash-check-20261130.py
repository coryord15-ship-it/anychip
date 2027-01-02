import os, subprocess, json, glob

out = {}

# 1) Most recent BugCheck event (System log, Event ID 1001, WER SystemErrorReporting)
ps = (
    "$e = Get-WinEvent -FilterHashtable @{LogName='System'; Id=1001} -MaxEvents 3 -ErrorAction SilentlyContinue; "
    "foreach ($x in $e) { Write-Output ('TIME: ' + $x.TimeCreated.ToString('o')); Write-Output $x.Message; Write-Output '---' }"
)
try:
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, text=True, timeout=120)
    out["bugcheck_events"] = (r.stdout or "").strip()[:3000]
    if r.stderr:
        out["bugcheck_stderr"] = r.stderr.strip()[:500]
except Exception as e:
    out["bugcheck_events"] = f"ERROR: {e}"

# 2) Kernel-Power 41 (unexpected shutdown) for the crash timestamp
ps2 = (
    "$e = Get-WinEvent -FilterHashtable @{LogName='System'; Id=41} -MaxEvents 2 -ErrorAction SilentlyContinue; "
    "foreach ($x in $e) { Write-Output ('TIME: ' + $x.TimeCreated.ToString('o')) }"
)
try:
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps2],
                       capture_output=True, text=True, timeout=120)
    out["kernel_power_41"] = (r.stdout or "").strip()[:500]
except Exception as e:
    out["kernel_power_41"] = f"ERROR: {e}"

# 3) Dump files
dumps = []
for p in [r"C:\Windows\MEMORY.DMP"] + glob.glob(r"C:\Windows\Minidump\*.dmp"):
    try:
        st = os.stat(p)
        dumps.append({"path": p, "size": st.st_size, "mtime": st.st_mtime})
    except Exception:
        pass
out["dump_files"] = dumps

print(json.dumps(out, indent=1))
