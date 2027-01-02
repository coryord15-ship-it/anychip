# confirm1-displays.py -- redo of Confirm 1's
# display enumeration with the PowerShell
# ${var}: delimiter fix (the first attempt
# died on InvalidVariableReferenceWithDrive).
# Read-only: no display settings are changed.
# ASCII only.
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def ps_out(cmd, timeout=180):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", cmd],
        capture_output=True, text=True, timeout=timeout)
    return ((r.stdout or "") + (r.stderr or "")).strip()


CS = r'''
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class Disp {
  [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Ansi)]
  public struct DISPLAY_DEVICE {
    public int cb;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=32)] public string DeviceName;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=128)] public string DeviceString;
    public int StateFlags;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=128)] public string DeviceID;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=128)] public string DeviceKey;
  }
  [DllImport("user32.dll", CharSet=CharSet.Ansi)]
  public static extern bool EnumDisplayDevices(string lpDevice, uint iDevNum, ref DISPLAY_DEVICE lpDisplayDevice, uint dwFlags);
}
"@
$i = 0
while ($true) {
  $dd = New-Object Disp+DISPLAY_DEVICE
  $dd.cb = [Runtime.InteropServices.Marshal]::SizeOf($dd)
  if (-not [Disp]::EnumDisplayDevices($null, $i, [ref]$dd, 0)) { break }
  "ADAPTER ${i}: $($dd.DeviceName) | $($dd.DeviceString) | StateFlags=$($dd.StateFlags) | ID=$($dd.DeviceID)"
  $j = 0
  while ($true) {
    $md = New-Object Disp+DISPLAY_DEVICE
    $md.cb = [Runtime.InteropServices.Marshal]::SizeOf($md)
    if (-not [Disp]::EnumDisplayDevices($dd.DeviceName, $j, [ref]$md, 0)) { break }
    "  MONITOR ${j}: $($md.DeviceString) | StateFlags=$($md.StateFlags) | ID=$($md.DeviceID)"
    $j++
  }
  $i++
}
'''

print("=== EnumDisplayDevices (StateFlags: "
      "1=AttachedToDesktop, 2=MirroringDriver, "
      "4=PrimaryDevice, 8=Mirrored) ===", flush=True)
print(ps_out(CS), flush=True)

print("=== Win32_VideoController ===", flush=True)
print(ps_out(
    "Get-CimInstance Win32_VideoController | "
    "ForEach-Object { $_.Name + ' | PNP ' + "
    "$_.PNPDeviceID + ' | driver ' + "
    "$_.DriverVersion + ' | current res ' + "
    "$_.CurrentHorizontalResolution + 'x' + "
    "$_.CurrentVerticalResolution + ' | status ' "
    "+ $_.Status }"), flush=True)

print("=== WmiMonitorID (connected monitors) ===",
      flush=True)
print(ps_out(
    "Get-CimInstance -Namespace root\\wmi "
    "-ClassName WmiMonitorID | ForEach-Object { "
    "$n = ($_.UserFriendlyName | Where-Object "
    "{$_ -ne 0} | ForEach-Object {[char]$_}) "
    "-join ''; $_.InstanceName + ' | ' + $n + "
    "' | active=' + $_.Active }"), flush=True)

print("CONFIRM1 DISPLAYS DONE", flush=True)
