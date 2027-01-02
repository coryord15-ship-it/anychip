import subprocess, sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def log(*a):
    print(*a, flush=True)

def run(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or ""), (r.stderr or ""), r.returncode
    except Exception as e:
        return "", f"EXC {e}", -1

def ps(script, timeout=240):
    return run(["powershell", "-NoProfile", "-Command", script], timeout=timeout)

# exact instance id of the present 9070 XT
o, e, rc = ps("$vc = Get-CimInstance Win32_VideoController | "
              "Where-Object { $_.Name -match '9070' } | Select-Object -First 1;"
              "Write-Output $vc.PNPDeviceID")
inst = o.strip().splitlines()[-1].strip() if o.strip() else ""
log("INSTANCE:", inst)

# 1) dump ALL device properties, filter for link/pci keys
dump_ps = f"""
$d = Get-PnpDevice -InstanceId '{inst}'
Write-Output ("STATUS: " + $d.Status + " PRESENT: " + $d.Present)
$d | Get-PnpDeviceProperty | ForEach-Object {{
  if ($_.KeyName -match 'Link|Pci|PCI|Express|Bar') {{
    Write-Output ($_.KeyName + " = " + $_.Data)
  }}
}}
"""
o, e, rc = ps(dump_ps)
log("--- ALL-PROPS FILTERED ---")
log(o or "(no matching properties)")
if e:
    log("ERR:", e[:500])

# 2) GUID-form DEVPKEY attempts (PCI device fmtid 3ab22e31-...)
guid_ps = f"""
foreach ($pid_ in 8,9,10,11,12,13) {{
  $k = '{{3ab22e31-8264-4b4e-9af5-a8d2d8e33e62}} ' + $pid_
  try {{
    $v = (Get-PnpDeviceProperty -InstanceId '{inst}' -KeyName $k -ErrorAction Stop).Data
    Write-Output ("$k = $v")
  }} catch {{ Write-Output ("$k = ERR") }}
}}
"""
o, e, rc = ps(guid_ps)
log("--- GUID KEYS ---")
log(o or "(none)")
if e:
    log("ERR:", e[:500])

# 3) pnputil properties (prints canonical DEVPKEY names)
o, e, rc = run(["pnputil", "/enum-devices", "/instanceid", inst, "/properties"],
               timeout=120)
log("--- PNPUTIL rc=", rc)
lines = [ln for ln in (o + "\n" + e).splitlines()
         if any(t in ln for t in ("Link", "PciDevice", "Express", "Rebar", "BAR"))]
for ln in lines[:60]:
    log(ln.rstrip())
if not lines:
    log("(no link lines in pnputil output; first 40 lines follow)")
    for ln in (o + "\n" + e).splitlines()[:40]:
        log(ln.rstrip())

log("EXT-E1-PCIE DONE")
