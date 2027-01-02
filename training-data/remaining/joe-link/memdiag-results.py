#!/usr/bin/env python3
# memdiag-results.py -- Joe Link job (runs on Cory's PC). READ-ONLY.
# Pulls the Windows Memory Diagnostic result from the System event log
# and shows the {memdiag} BCD settings, so Joe can tell whether the
# overnight test ran and whether it found errors.
# Changes nothing. Never reboots.

import subprocess
import sys
from datetime import datetime


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return p.returncode, ((p.stdout or "") + (p.stderr or "")).strip()
    except Exception as e:
        return -1, f"EXCEPTION: {e}"


PS = (
    "Get-WinEvent -FilterHashtable @{LogName='System'; "
    "ProviderName='Microsoft-Windows-MemoryDiagnostics-Results'} "
    "-MaxEvents 10 -ErrorAction SilentlyContinue | "
    "ForEach-Object { $_.TimeCreated.ToString('o') + ' | Id=' + $_.Id + ' | ' + $_.Message }"
)


def main():
    print(f"memdiag-results start {datetime.now().isoformat(timespec='seconds')}")
    code, out = run(["powershell", "-NoProfile", "-Command", PS])
    print(f"--- MemoryDiagnostics-Results events (exit {code}) ---")
    print(out if out else "(no MemoryDiagnostics-Results events found)")
    code, out = run(["bcdedit", "/enum", "{memdiag}"])
    print(f"--- bcdedit /enum {{memdiag}} (exit {code}) ---")
    print(out if out else "(no output -- note: needs elevation to read)")
    print("RESULT=READ_ONLY_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
