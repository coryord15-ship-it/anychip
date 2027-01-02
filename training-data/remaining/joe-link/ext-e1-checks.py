import os, re, subprocess, sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def log(*a):
    print(*a, flush=True)

def run(cmd, timeout=120, cwd=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.stdout or "", r.stderr or "", r.returncode
    except Exception as e:
        return "", f"EXC {e}", -1

def ps(script, timeout=180):
    out, err, rc = run(["powershell", "-NoProfile", "-Command", script],
                       timeout=timeout)
    return out.strip(), err.strip(), rc

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"

# ---------------- clean-machine gate ----------------
log("=== GATE ===")
out, _, _ = ps("$o=Get-CimInstance Win32_OperatingSystem;"
               "Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))")
log("FREE_RAM_GB =", out)
out, _, _ = ps("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
               ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
               "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage')"
               ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
               "Write-Output ('DED_MB=' + [math]::Round($d.Sum/1MB,1));"
               "Write-Output ('SHR_MB=' + [math]::Round($s.Sum/1MB,1))")
log(out)
tl, _, _ = run(["tasklist"], timeout=60)
low = tl.lower()
for n in ("llama-bench.exe", "llama-server.exe", "llama-cli.exe",
          "test-backend-ops.exe", "lm studio.exe", "llama-perplexity.exe"):
    log("PROC", n, "RUNNING" if n in low else "absent")
lm = [ln for ln in tl.splitlines() if "lm studio" in ln.lower()]
log("LMSTUDIO lines:", len(lm))

# ---------------- folder inventory (#18 + #29) ----------------
log("=== B12843 FOLDER ===")
if os.path.isdir(VK):
    for name in sorted(os.listdir(VK)):
        p = os.path.join(VK, name)
        if os.path.isfile(p):
            log(f"FILE {name} {os.path.getsize(p)}")
        else:
            log(f"DIR  {name}")
else:
    log("FOLDER MISSING:", VK)

# version strings from the shipped binaries
for exe in ("llama-bench.exe", "llama-cli.exe"):
    p = os.path.join(VK, exe)
    if os.path.isfile(p):
        o, e, rc = run([p, "--version"], timeout=60)
        log(f"--- {exe} --version rc={rc}")
        log((o + e).strip()[:600])

# ---------------- #18 binary string scan ----------------
log("=== 18 BINARY SCAN ===")
needles = [b"32395", b"mul_mm_cm1", b"mul_mm", b"cm1"]
for name in sorted(os.listdir(VK)) if os.path.isdir(VK) else []:
    p = os.path.join(VK, name)
    if not os.path.isfile(p) or not name.lower().endswith((".exe", ".dll")):
        continue
    try:
        data = open(p, "rb").read()
    except Exception as ex:
        log(name, "READ FAIL", ex)
        continue
    hits = {n.decode(): (data.count(n)) for n in needles}
    log(name, "size", len(data), hits)

# ---------------- #27 PCIe link + ReBAR (read-only) ----------------
log("=== 27 PCIE / SAM ===")
o, e, rc = ps("Get-CimInstance Win32_VideoController | ForEach-Object {"
              " Write-Output ('GPU: ' + $_.Name + ' | DRV: ' + $_.DriverVersion"
              " + ' | PNP: ' + $_.PNPDeviceID) }")
log(o or e)

link_ps = r"""
$devs = Get-PnpDevice -Class Display | Where-Object { $_.FriendlyName -match '9070|Radeon' }
foreach ($d in $devs) {
  Write-Output ("DEV: " + $d.FriendlyName + " | " + $d.InstanceId)
  foreach ($k in 'DEVPKEY_Device_PciDevice_CurrentLinkWidth',
                 'DEVPKEY_Device_PciDevice_CurrentLinkSpeed',
                 'DEVPKEY_Device_PciDevice_MaxLinkWidth',
                 'DEVPKEY_Device_PciDevice_MaxLinkSpeed') {
    try {
      $v = ($d | Get-PnpDeviceProperty -KeyName $k -ErrorAction Stop).Data
      Write-Output ("  $k = $v")
    } catch { Write-Output ("  $k = ERR " + $_.Exception.Message) }
  }
}
"""
o, e, rc = ps(link_ps)
log(o or ("ERR " + e))

rebar_ps = r"""
$base = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
Get-ChildItem $base -ErrorAction SilentlyContinue | ForEach-Object {
  $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue
  if ($p.DriverDesc -match '9070|Radeon') {
    Write-Output ("CLASSKEY " + $_.PSChildName + " DESC=" + $p.DriverDesc)
    if ($p.qwMemorySize) { Write-Output ("  qwMemorySize=" + $p.qwMemorySize) }
    $p.PSObject.Properties | Where-Object { $_.Name -match 'rebar|resize|smartaccess|\bSAM\b|Bar' } |
      ForEach-Object { Write-Output ("  HIT " + $_.Name + " = " + $_.Value) }
  }
}
foreach ($svc in 'amduw23g','amdkmdag') {
  $k = "HKLM:\SYSTEM\CurrentControlSet\Services\$svc"
  if (Test-Path $k) {
    Write-Output ("SVC $svc present")
    $p = Get-ItemProperty $k -ErrorAction SilentlyContinue
    $p.PSObject.Properties | Where-Object { $_.Name -match 'rebar|resize|smartaccess' } |
      ForEach-Object { Write-Output ("  HIT " + $_.Name + " = " + $_.Value) }
  }
}
"""
o, e, rc = ps(rebar_ps)
log(o or ("ERR " + e))

bar_ps = r"""
$vc = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match '9070' } | Select-Object -First 1
$frag = ($vc.PNPDeviceID -split '\\')[1]
Write-Output ("FRAG=" + $frag)
Get-CimInstance Win32_PnPAllocatedResource | Where-Object { $_.Dependent -like "*$frag*" } | ForEach-Object {
  if ($_.Antecedent -match 'Win32_DeviceMemoryAddress') {
    if ($_.Antecedent -match 'StartingAddress="(\d+)"' ) { $s = [uint64]$Matches[1] }
    if ($_.Antecedent -match 'EndingAddress="(\d+)"' ) { $en = [uint64]$Matches[1] }
    if ($s -ne $null -and $en -ne $null) {
      Write-Output ("MEMRANGE bytes=" + ($en - $s + 1) + " GB=" + [math]::Round(($en - $s + 1)/1GB, 3))
    }
  }
}
"""
o, e, rc = ps(bar_ps)
log(o or ("ERR " + e))

# ---------------- #29 test-backend-ops ----------------
log("=== 29 TEST-BACKEND-OPS ===")
cands = []
if os.path.isdir(VK):
    for name in os.listdir(VK):
        if "backend" in name.lower() and name.lower().endswith(".exe"):
            cands.append(name)
log("candidates:", cands)
tbo = os.path.join(VK, "test-backend-ops.exe")
if os.path.isfile(tbo):
    for op in ("FLASH_ATTN_EXT", "FLASH_ATTN"):
        o, e, rc = run([tbo, "perf", "-o", op], timeout=600, cwd=VK)
        log(f"--- perf -o {op} rc={rc}")
        log((o or "")[:3000])
        if e:
            log("STDERR:", e[:1000])
else:
    log("test-backend-ops.exe NOT in release folder - no run (per brief)")

log("EXT-E1 DONE")
