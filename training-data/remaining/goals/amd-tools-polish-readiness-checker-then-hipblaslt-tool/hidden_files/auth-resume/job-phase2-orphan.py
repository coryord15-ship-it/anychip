#!/usr/bin/env python3
import os, subprocess
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print(sh("ps aux | grep -iE 'llama|perplexity' | grep -v grep; echo ---; "
         "rocm-smi --showmeminfo vram 2>&1 | grep -E 'GPU\\[|Used' | "
         "head -8; echo ---; free -g | head -2"))
print("=== done ===")
