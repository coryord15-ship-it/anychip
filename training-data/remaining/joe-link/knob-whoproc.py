import subprocess

ps = ("Get-CimInstance Win32_Process -Filter \"Name='llama-bench.exe'\" | "
      "ForEach-Object { Write-Output (\"PID=\" + $_.ProcessId); "
      "Write-Output (\"PPID=\" + $_.ParentProcessId); "
      "Write-Output (\"CREATED=\" + $_.CreationDate); "
      "Write-Output (\"CMD=\" + $_.CommandLine); Write-Output '---' }")
r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                   capture_output=True, text=True, timeout=120)
print(r.stdout)
print(r.stderr[-300:] if r.stderr else "")
print("WHOPROC DONE")
