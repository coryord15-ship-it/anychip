# confirm1-displays2.py -- monitor -> adapter
# mapping via PnP parentage (works from a
# non-interactive session, unlike
# EnumDisplayDevices). Read-only.
# PCI VEN_1002 DEV_7550 = RX 9070 XT;
# DEV_13C0 = Ryzen iGPU (from the
# Win32_VideoController dump).
# ASCII only.
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def ps_out(cmd, timeout=180):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", cmd],
        capture_output=True, text=True, timeout=timeout)
    return ((r.stdout or "") + (r.stderr or "")).strip()


print("=== Monitor PnP parents ===", flush=True)
print(ps_out(
    "Get-PnpDevice -Class Monitor | "
    "ForEach-Object { $p = (Get-PnpDeviceProperty "
    "-InstanceId $_.InstanceId -KeyName "
    "'DEVPKEY_Device_Parent').Data; "
    "$_.InstanceId + ' | status ' + $_.Status + "
    "' | parent: ' + $p }"), flush=True)

print("=== Display-class devices (adapters) ===",
      flush=True)
print(ps_out(
    "Get-PnpDevice -Class Display | "
    "ForEach-Object { $_.InstanceId + ' | ' + "
    "$_.FriendlyName + ' | status ' + $_.Status }"),
    flush=True)

print("=== GraphicsDrivers Configuration keys "
      "(active adapter+monitor pairings) ===",
      flush=True)
print(ps_out(
    "Get-ChildItem 'HKLM:\\SYSTEM\\CurrentControlSet"
    "\\Control\\GraphicsDrivers\\Configuration' | "
    "ForEach-Object { $_.PSChildName }"),
    flush=True)

print("CONFIRM1 DISPLAYS2 DONE", flush=True)
