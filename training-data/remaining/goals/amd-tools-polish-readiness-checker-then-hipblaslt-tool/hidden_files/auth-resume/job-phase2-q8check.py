#!/usr/bin/env python3
import os, subprocess, time
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

Q8 = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-blk_int8el_b16.gguf"
s1 = os.path.getsize(Q8) if os.path.exists(Q8) else -1
time.sleep(20)
s2 = os.path.getsize(Q8) if os.path.exists(Q8) else -1
print(f"Q8 size: {s1} -> {s2} (growing: {s2 > s1})")
print(sh("ps -eo pid,stat,etime,comm | grep -iE 'llama|quant' | "
         "grep -v grep; echo ---; "
         "journalctl --since '06:24' 2>/dev/null | grep -iE 'oomd|Killed "
         "/user' | tail -4; echo ---; "
         "systemctl --user show joe-link.service -p "
         "NRestarts,ActiveEnterTimestamp | head -3"))
print("=== done ===")
