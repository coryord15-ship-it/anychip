# pc-inventory-live.py -- read-only WMI inventory of Cory's PC.
# One PowerShell CIM sweep -> JSON -> rendered text.
# No changes, no loads, LM Studio untouched. ASCII only.
import json
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$out = [ordered]@{}

$os = Get-CimInstance Win32_OperatingSystem
$out.OS = [ordered]@{
  Caption = $os.Caption
  Version = $os.Version
  BuildNumber = $os.BuildNumber
  Architecture = $os.OSArchitecture
}

$cs = Get-CimInstance Win32_ComputerSystem
$out.Computer = [ordered]@{
  Name = $cs.Name
  Manufacturer = $cs.Manufacturer
  Model = $cs.Model
  TotalPhysicalMemory = $cs.TotalPhysicalMemory
}

$out.CPU = @(Get-CimInstance Win32_Processor | ForEach-Object {
  [ordered]@{
    Name = $_.Name
    Cores = $_.NumberOfCores
    LogicalProcessors = $_.NumberOfLogicalProcessors
    MaxClockMHz = $_.MaxClockSpeed
  }
})

$out.GPU = @(Get-CimInstance Win32_VideoController | ForEach-Object {
  [ordered]@{
    Name = $_.Name
    DriverVersion = $_.DriverVersion
    AdapterRAM = $_.AdapterRAM
    CurrentHRes = $_.CurrentHorizontalResolution
    CurrentVRes = $_.CurrentVerticalResolution
  }
})

$vram = @()
$classRoot = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
Get-ChildItem $classRoot | ForEach-Object {
  $p = Get-ItemProperty $_.PSPath
  $qw = $p.'HardwareInformation.qwMemorySize'
  if ($qw) {
    $vram += [ordered]@{ Desc = $p.DriverDesc; QwMemorySize = $qw }
  }
}
$out.GPUVRAMRegistry = $vram

$out.RAMSticks = @(Get-CimInstance Win32_PhysicalMemory | ForEach-Object {
  [ordered]@{
    DeviceLocator = $_.DeviceLocator
    BankLabel = $_.BankLabel
    Capacity = $_.Capacity
    Speed = $_.Speed
    ConfiguredClockSpeed = $_.ConfiguredClockSpeed
    Manufacturer = $_.Manufacturer
    PartNumber = ($_.PartNumber).Trim()
  }
})

$bb = Get-CimInstance Win32_BaseBoard
$out.BaseBoard = [ordered]@{
  Manufacturer = $bb.Manufacturer
  Product = $bb.Product
  Version = $bb.Version
}

$out.Disks = @(Get-CimInstance Win32_DiskDrive | ForEach-Object {
  [ordered]@{
    Model = $_.Model
    Size = $_.Size
    InterfaceType = $_.InterfaceType
    MediaType = $_.MediaType
  }
})

$out.Volumes = @(Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | ForEach-Object {
  [ordered]@{
    Letter = $_.DeviceID
    VolumeName = $_.VolumeName
    Size = $_.Size
    FreeSpace = $_.FreeSpace
    FileSystem = $_.FileSystem
  }
})

$out.Monitors = @(Get-CimInstance -Namespace root\wmi -ClassName WmiMonitorID | ForEach-Object {
  $nm = -join ($_.UserFriendlyName | Where-Object { $_ -ne 0 } | ForEach-Object { [char]$_ })
  $mf = -join ($_.ManufacturerName | Where-Object { $_ -ne 0 } | ForEach-Object { [char]$_ })
  [ordered]@{ Name = $nm; Manufacturer = $mf; Active = $_.Active; InstanceName = $_.InstanceName }
})

$out.NetworkAdapters = @(Get-CimInstance Win32_NetworkAdapter -Filter "PhysicalAdapter=true" | ForEach-Object {
  [ordered]@{ Name = $_.Name; ConnectionID = $_.NetConnectionID }
})

$out | ConvertTo-Json -Depth 5
"""


def gb(n):
    if n is None:
        return "?"
    return f"{n / 1e9:.1f} GB"


def main():
    print("=== PC LIVE INVENTORY (read-only WMI sweep) ===",
          flush=True)
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", PS],
        capture_output=True, text=True, timeout=300)
    raw = r.stdout or ""
    if r.stderr:
        print("PS stderr (first 500):", r.stderr[:500], flush=True)
    i, j = raw.find("{"), raw.rfind("}")
    if i < 0 or j <= i:
        print("NO JSON IN PS OUTPUT. Raw output follows:",
              flush=True)
        print(raw[:4000], flush=True)
        print("INVENTORY FAILED", flush=True)
        return
    d = json.loads(raw[i:j + 1])

    o = d.get("OS") or {}
    print(f"\nOS: {o.get('Caption')} | version {o.get('Version')}"
          f" | build {o.get('BuildNumber')}"
          f" | {o.get('Architecture')}", flush=True)

    c = d.get("Computer") or {}
    print(f"Computer: {c.get('Name')} | {c.get('Manufacturer')}"
          f" {c.get('Model')} | TotalPhysicalMemory"
          f" {gb(c.get('TotalPhysicalMemory'))}", flush=True)

    for cpu in d.get("CPU") or []:
        print(f"CPU: {cpu.get('Name')} | cores {cpu.get('Cores')}"
              f" | logical {cpu.get('LogicalProcessors')}"
              f" | max clock {cpu.get('MaxClockMHz')} MHz",
              flush=True)

    for g in d.get("GPU") or []:
        print(f"GPU: {g.get('Name')} | driver {g.get('DriverVersion')}"
              f" | AdapterRAM {gb(g.get('AdapterRAM'))}"
              f" | current res {g.get('CurrentHRes')}x"
              f"{g.get('CurrentVRes')}", flush=True)
    for v in d.get("GPUVRAMRegistry") or []:
        print(f"GPU VRAM (registry qwMemorySize): {v.get('Desc')}"
              f" = {gb(v.get('QwMemorySize'))}", flush=True)

    total_ram = 0
    for s in d.get("RAMSticks") or []:
        total_ram += s.get("Capacity") or 0
        print(f"RAM stick: {s.get('DeviceLocator')}"
              f" ({s.get('BankLabel')}) | {gb(s.get('Capacity'))}"
              f" | rated {s.get('Speed')} MT/s"
              f" | CONFIGURED {s.get('ConfiguredClockSpeed')} MT/s"
              f" | {s.get('Manufacturer')} {s.get('PartNumber')}",
              flush=True)
    print(f"RAM total (sum of sticks): {gb(total_ram)}", flush=True)

    b = d.get("BaseBoard") or {}
    print(f"Motherboard: {b.get('Manufacturer')} {b.get('Product')}"
          f" | version {b.get('Version')}", flush=True)

    for dk in d.get("Disks") or []:
        print(f"Disk: {dk.get('Model')} | {gb(dk.get('Size'))}"
              f" | {dk.get('InterfaceType')} | {dk.get('MediaType')}",
              flush=True)
    for v in d.get("Volumes") or []:
        print(f"Volume: {v.get('Letter')} '{v.get('VolumeName')}'"
              f" | {gb(v.get('Size'))} total"
              f" | {gb(v.get('FreeSpace'))} free"
              f" | {v.get('FileSystem')}", flush=True)

    mons = d.get("Monitors") or []
    if mons:
        for m in mons:
            print(f"Monitor: {m.get('Name')} | mfr"
                  f" {m.get('Manufacturer')} | active"
                  f" {m.get('Active')} | {m.get('InstanceName')}",
                  flush=True)
    else:
        print("Monitor: (WmiMonitorID returned nothing)", flush=True)

    for n in d.get("NetworkAdapters") or []:
        print(f"NIC: {n.get('Name')} | {n.get('ConnectionID')}",
              flush=True)

    print("\n=== RAW JSON ===", flush=True)
    print(json.dumps(d, indent=1), flush=True)
    print("\nPC INVENTORY DONE", flush=True)


main()
