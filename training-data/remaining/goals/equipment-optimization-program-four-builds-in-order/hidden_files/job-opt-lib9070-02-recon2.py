#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return str(e)
out("=== PHASES LIB9070"); out(open("~/joe-link/opt-lib9070-phases.json").read())
out("=== PHASES PLAN (items 4 only)"); 
import json; d=json.load(open("~/joe-link/opt-plan-phases.json")); out(json.dumps(d["items"][4], indent=1))
out("=== GPU NAME"); out(run("rocm-smi --showproductname | grep -i -A1 9070; rocminfo 2>/dev/null | grep -m2 'Name:'"))
out("=== TN EXTENSION"); out(run("ls -la ~/hipblaslt-override/; echo ---; cat ~/hipblaslt-override/TN-EXTENSION.md"))
out("=== HUNT-PICKS DIR"); out(run("ls -la ~/hunt-picks/ | head -50"))
out("=== AB JOB SCRIPT HEAD"); out(run("wc -l ~/amd-tools/job-20261211-phase1-ab.py; head -120 ~/amd-tools/job-20261211-phase1-ab.py"))
out("[done] opt-lib9070-02-recon2")
