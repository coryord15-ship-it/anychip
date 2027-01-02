#!/usr/bin/env python3
# memdiag-arm.py -- Joe Link job (runs on Cory's PC)
# Arms the Windows Memory Diagnostic for the NEXT boot only:
#   TESTMIX = EXTENDED, PASSCOUNT = 2, one-time bootsequence {memdiag}.
# This job does NOT reboot the machine and changes nothing else.
# If the agent is not elevated, it reports NOT_ELEVATED and stops
# before touching the BCD.

import ctypes
import subprocess
import sys
from datetime import datetime


def run(cmd):
    """Run a command, return (exit_code, combined_output_text)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode, out.strip()
    except Exception as e:
        return -1, f"EXCEPTION: {e}"


def main():
    print(f"memdiag-arm start {datetime.now().isoformat(timespec='seconds')}")
    try:
        is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception as e:
        print(f"admin check failed: {e}")
        is_admin = False
    import getpass
    print(f"user={getpass.getuser()} elevated={is_admin}")

    code, out = run(["bcdedit", "/enum", "{memdiag}"])
    print(f"--- bcdedit /enum {{memdiag}} (exit {code}) ---")
    print(out if out else "(no output)")
    if code != 0:
        print("RESULT=NO_MEMDIAG_ENTRY")
        return 4

    code, out = run(["bcdedit", "/enum", "{bootmgr}"])
    print(f"--- bcdedit /enum {{bootmgr}} BEFORE (exit {code}) ---")
    print(out if out else "(no output)")

    if not is_admin:
        print("RESULT=NOT_ELEVATED")
        return 3

    steps = [
        (["bcdedit", "/set", "{memdiag}", "testmix", "EXTENDED"], "set testmix EXTENDED"),
        (["bcdedit", "/set", "{memdiag}", "passcount", "2"], "set passcount 2"),
        (["bcdedit", "/bootsequence", "{memdiag}"], "set one-time bootsequence {memdiag}"),
    ]
    for cmd, label in steps:
        code, out = run(cmd)
        print(f"step [{label}] exit={code} out={out!r}")
        if code != 0:
            print(f"RESULT=FAILED_AT_STEP:{label}")
            return 5

    code, out = run(["bcdedit", "/enum", "{memdiag}"])
    print(f"--- bcdedit /enum {{memdiag}} AFTER (exit {code}) ---")
    print(out if out else "(no output)")
    code, out = run(["bcdedit", "/enum", "{bootmgr}"])
    print(f"--- bcdedit /enum {{bootmgr}} AFTER (exit {code}) ---")
    print(out if out else "(no output)")

    print("RESULT=ARMED testmix=EXTENDED passcount=2 bootsequence=memdiag (one-time)")
    print("NOTE: no reboot issued by this job.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
