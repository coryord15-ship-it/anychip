# cleanup-idle-check.py -- read-only: list llama-related processes
# and report free space on C: and D:. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ps = (
    "Get-Process | Where-Object { $_.ProcessName -match 'llama' } | "
    "Select-Object ProcessName, Id, "
    "@{N='WS_MB';E={[math]::Round($_.WorkingSet64/1MB)}} | "
    "Format-Table -AutoSize | Out-String -Width 200"
)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command", ps],
    capture_output=True, text=True, timeout=60)
out = (r.stdout or "").strip()
print("LLAMA PROCESSES:")
print(out if out else "(none)")
print("powershell rc:", r.returncode,
      (r.stderr or "")[:200])

for letter in ("C", "D"):
    try:
        total, used, free = __import__("shutil").disk_usage(
            letter + ":\\")
        print(f"{letter}: free {free/1e9:.2f} GB of "
              f"{total/1e9:.2f} GB total")
    except Exception as e:
        print(f"{letter}: disk_usage ERR {e!r}")
print("IDLE CHECK DONE")
