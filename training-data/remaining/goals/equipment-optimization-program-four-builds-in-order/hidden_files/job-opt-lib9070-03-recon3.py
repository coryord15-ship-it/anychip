#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return str(e)
out("=== TN EXTENSION MD ===")
out(run("cat ~/hipblaslt-override/TN-EXTENSION.md"))
out("=== OVERRIDE LIB LIST ===")
out(run("ls -la ~/hipblaslt-override/library/; cat ~/hipblaslt-override/*.json 2>/dev/null | head -40"))
out("=== PROOF1201 ===")
out(run("ls -la ~/joe-link/gap-probe/ | head -30; file ~/joe-link/gap-probe/proof1201"))
out("[done] opt-lib9070-03-recon3")
