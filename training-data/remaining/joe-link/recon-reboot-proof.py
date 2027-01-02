# Recon for the reboot-proof setup: account identity facts only.
# NO passwords are read, requested, or printed by this job.
import os
import subprocess
import winreg


def run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (r.stdout or "").strip(), (r.stderr or "").strip(), r.returncode
    except Exception as e:
        return "", f"EXC: {e}", -1


print("=== whoami ===")
out, err, rc = run(["whoami"])
print(out or err)

print("=== whoami /upn ===")
out, err, rc = run(["whoami", "/upn"])
print(f"rc={rc} out={out!r} err={err!r}")

print("=== environment ===")
for k in ("USERNAME", "USERDOMAIN", "USERPROFILE", "COMPUTERNAME",
          "LOGONSERVER"):
    print(f"{k} = {os.environ.get(k)!r}")

print("=== hostname ===")
out, err, rc = run(["hostname"])
print(out or err)

print("=== IdentityCRL StoredIdentities (MSA link check) ===")
try:
    key = winreg.OpenKey(
        winreg.HKEY_CURRENT_USER,
        r"Software\Microsoft\IdentityCRL\StoredIdentities")
    i = 0
    found = []
    while True:
        try:
            found.append(winreg.EnumKey(key, i))
            i += 1
        except OSError:
            break
    print("subkeys:", found if found else "(none)")
except FileNotFoundError:
    print("(key not present)")
except Exception as e:
    print("EXC:", e)

print("=== whoami /user (SID) ===")
out, err, rc = run(["whoami", "/user"])
print(out or err)

print("=== DONE ===")
