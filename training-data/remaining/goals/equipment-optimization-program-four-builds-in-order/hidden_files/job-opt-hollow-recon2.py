#!/usr/bin/env python3
import subprocess, time
try:
    import os; os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return f"ERR {e}"
out("PHASES_HOLLOW "+run("cat ~/joe-link/opt-hollow-phases.json")[:3500])
out("PHASES_PLAN "+run("cat ~/joe-link/opt-plan-phases.json")[:2000])
out("SRC "+run("git -C ~/src/rocm-libraries rev-parse HEAD; git -C ~/src/rocm-libraries log --oneline -1; ls ~/src/rocm-libraries/projects/; ls -d ~/*gfx1010-install* 2>/dev/null; ls ~/rocblas-gfx1010-install/lib 2>/dev/null | head; ls ~/src/rocm-libraries/projects/rocblas/build* -d 2>/dev/null; find ~/src/rocm-libraries/projects/rocblas -maxdepth 1 -name 'build*'")[:3000])
out("MIOpenSRC "+run("find / -maxdepth 4 -iname 'MIOpen' -type d 2>/dev/null | grep -v proc | head; ls ~/src/")[:2000])
out("DISK "+run("df -h /home | tail -1; du -sh ~/src/rocm-libraries 2>/dev/null; ls ~/*.log 2>/dev/null | head; grep -rn 'rocblas' ~/joe-link/*.json 2>/dev/null | head -3; find ~ -maxdepth 2 -name '*1010*' | head -30")[:3000])
out("[done] recon2")
