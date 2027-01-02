#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd):
    r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
    out((r.stdout or "")+(r.stderr or ""))
out("DF"); run("df -h /home /mnt/nvme-stage /mnt/win-c 2>&1; df -B1 /home /mnt/nvme-stage 2>&1")
out("HOME TOP DIRS"); run("du -sh ~/q1 ~/src 2>/dev/null; ls -lh ~/q1/models/qwen4-35b-a3b/ 2>&1")
out("SPEED TEST HEAD"); run("curl -sI -L https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf 2>&1 | grep -i -E 'x-linked-size|x-linked-etag|HTTP/'")
out("JOB02 DONE")
