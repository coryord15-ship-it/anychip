#!/usr/bin/env python3
import os, subprocess
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

# match by exact comm (15-char kernel truncation), not cmdline text
print(sh("ps -eo pid,stat,etime,comm | awk '$4 ~ /^llama/ {print}'; "
         "echo ---; free -g | head -2; uptime"))
print("=== done ===")
