#!/usr/bin/env python3
import os, subprocess, time
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== all llama-ish processes (pid, state, etime, cmd) ===")
print(sh("ps -eo pid,stat,etime,comm,args | grep -iE 'llama|job\\.py' | "
         "grep -v grep"))
print("=== per-process IO for any llama pid ===")
print(sh("for p in $(pgrep -f llama); do echo \"pid $p:\"; "
         "grep -E 'read_bytes|write_bytes' /proc/$p/io 2>/dev/null; "
         "cat /proc/$p/status 2>/dev/null | grep -E 'State|VmRSS'; done; "
         "echo end"))
print("=== load / mem ===")
print(sh("uptime; free -g | head -2; "
         "grep -E 'pgpgin|pgmajfault' /proc/vmstat"))
print("=== top cpu ===")
print(sh("ps -eo pid,pcpu,stat,etime,comm --sort=-pcpu | head -8"))
print("=== done ===")
