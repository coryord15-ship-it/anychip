#!/usr/bin/env python3
import subprocess, os
os.nice(10)
def run(cmd):
    r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return (r.stdout or "")+(r.stderr or "")
print("=== BUILD PROCS ===", flush=True)
print(run("ps aux | grep -E 'cmake|gmake|tensilelite|amdclang|create-library' | grep -v grep | head -15"), flush=True)
print("=== DONE FILE / LOG ===", flush=True)
print(run("ls -la ~/hipblaslt-gfx1201-build.done 2>/dev/null; cat ~/hipblaslt-gfx1201-build.done 2>/dev/null; wc -l ~/hipblaslt-gfx1201-build.log; tail -3 ~/hipblaslt-gfx1201-build.log"), flush=True)
print("=== TENSILE OUT ===", flush=True)
print(run("ls ~/hipblaslt-1201-build/Tensile/ 2>/dev/null | head; du -sh ~/hipblaslt-1201-build/Tensile 2>/dev/null; ls ~/hipblaslt-1201-build/Tensile/library 2>/dev/null | head -5; find ~/hipblaslt-1201-build -name '*.stamp' | head"), flush=True)
print("[done] opt-lib9070-14-diag", flush=True)
