# verify-reboot-proof.py -- READ-ONLY check that SETUP-REBOOT-PROOF.bat landed.
# Changes nothing. Reads exactly three things:
#   1. Startup shortcut "Joe Link.lnk" (exists? target?)
#   2. Winlogon AutoAdminLogon + DefaultUserName ONLY (no password values)
#   3. tools\Autologon64.exe presence
import os
import subprocess
import winreg

# 1. Startup shortcut
startup = os.path.join(
    os.environ["APPDATA"], "Microsoft", "Windows", "Start Menu",
    "Programs", "Startup")
lnk = os.path.join(startup, "Joe Link.lnk")
print("SHORTCUT_PATH:", lnk)
print("SHORTCUT_EXISTS:", os.path.exists(lnk))
if os.path.exists(lnk):
    ps = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('"
        + lnk.replace("'", "''") + "'); $s.TargetPath"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, text=True, timeout=60)
        print("SHORTCUT_TARGET:", out.stdout.strip())
        if out.returncode != 0:
            print("SHORTCUT_TARGET_ERROR:", out.stderr.strip()[:300])
    except Exception as e:
        print("SHORTCUT_TARGET_ERROR:", repr(e))

# 2. Auto-logon registry values (ONLY the two named values)
key_path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon"
try:
    k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path, 0, winreg.KEY_READ)
    for name in ("AutoAdminLogon", "DefaultUserName"):
        try:
            val, _typ = winreg.QueryValueEx(k, name)
            print("REG_" + name + ":", val)
        except FileNotFoundError:
            print("REG_" + name + ": <not set>")
    winreg.CloseKey(k)
except Exception as e:
    print("REG_ERROR:", repr(e))

# 3. Autologon exe
exe = r"D:\Dropbox\Dropbox\joe-link\tools\Autologon64.exe"
print("AUTOLOGON_EXE:", exe)
print("AUTOLOGON_EXE_EXISTS:", os.path.exists(exe))
print("DONE")
