import subprocess


def run(cmd, timeout=60):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "").strip(), (r.stderr or "").strip(), r.returncode


def ps(script, timeout=60):
    return run(["powershell", "-NoProfile", "-NonInteractive",
                "-Command", script], timeout)


# Method 1: tasklist (sees all sessions)
out, err, rc = run(["tasklist", "/FI", "IMAGENAME eq firefox.exe",
                    "/FO", "CSV", "/NH"])
print("TASKLIST_RC:", rc)
print("TASKLIST_OUT:", out if out else "(empty)")
if err:
    print("TASKLIST_ERR:", err)

# Method 2: CIM query
out, err, rc = ps(
    "Get-CimInstance Win32_Process -Filter \"Name='firefox.exe'\" | "
    "Select-Object ProcessId, CreationDate | Format-List | Out-String")
print("CIM_RC:", rc)
print("CIM_OUT:", out if out else "(empty)")
if err:
    print("CIM_ERR:", err)

# Method 3: any process with 'firefox' or 'mozilla' in the name
out, err, rc = ps(
    "Get-Process | Where-Object { $_.ProcessName -match 'firefox|mozilla' } "
    "| Select-Object Id, ProcessName | Format-Table -AutoSize | Out-String")
print("NAME_MATCH_OUT:", out if out else "(empty)")

# Method 4: visible top-level windows and their owning processes
out, err, rc = ps(
    "Get-Process | Where-Object { $_.MainWindowTitle -ne '' } | "
    "Select-Object Id, ProcessName, MainWindowTitle | "
    "Format-Table -AutoSize | Out-String -Width 300")
print("WINDOWS_OUT:")
print(out if out else "(empty)")
if err:
    print("WINDOWS_ERR:", err)
