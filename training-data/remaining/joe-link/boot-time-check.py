import subprocess
out = subprocess.run(["powershell","-NoProfile","-NonInteractive","-Command","(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('yyyy-MM-dd HH:mm:ss')"], capture_output=True, text=True, timeout=60)
print("LAST_BOOT_UP_TIME:", out.stdout.strip())
if out.stderr.strip():
    print("STDERR:", out.stderr.strip()[:500])
print("DONE")
