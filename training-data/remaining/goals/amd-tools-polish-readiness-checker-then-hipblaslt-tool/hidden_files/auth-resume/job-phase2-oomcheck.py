#!/usr/bin/env python3
import os, subprocess
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print(sh("journalctl --user -u joe-link* --since '05:16' --until "
         "'05:24' 2>/dev/null | tail -15; echo ===; "
         "journalctl --since '05:16' --until '05:24' 2>/dev/null | "
         "grep -iE 'oom|killed' | tail -10; echo ===; "
         "systemctl --user status joe-link-linux 2>/dev/null | "
         "head -6; free -g | head -2"))
print("=== done ===")
