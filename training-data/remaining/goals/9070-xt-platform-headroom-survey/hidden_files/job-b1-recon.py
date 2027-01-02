#!/usr/bin/env python3
"""Survey B1 recon: how the Dec 11 bypass works on-box (mechanism, tools,
library files), and which Tensile tables exist for gfx1201 (NN vs transposed)."""
import os, subprocess
os.nice(10)
HOME = "~"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"ERR {e}"
out("== bypass package tree")
out(run(f"find {HOME}/hipblaslt-bypass-gfx1201 -maxdepth 2 | head -30; echo ---; ls {HOME}/hipblaslt-override/ 2>/dev/null; ls {HOME}/hipblaslt-override/library/ 2>/dev/null | head"))
out("== kernel-pick tools")
out(run(f"ls -la {HOME}/tools/hipblaslt-kernel-pick/ {HOME}/tools/hipblaslt-kernel-pick/verify/ 2>/dev/null; ls {HOME}/proof1201* {HOME}/hipblaslt-*/proof1201* 2>/dev/null"))
out("== proof tool usage (first lines of any source/readme)")
out(run(f"find {HOME} -maxdepth 3 -name 'proof1201*' 2>/dev/null; find {HOME}/tools -name '*.md' | head; head -40 {HOME}/tools/hipblaslt-kernel-pick/README* 2>/dev/null"))
out("== stock hipblaslt library files for gfx1201")
out(run("ls /opt/rocm/lib/hipblaslt/library/ | grep -E 'gfx1201' | head -40; echo ---; ls /opt/rocm/lib/hipblaslt/library/ | wc -l"))
out("== side-copy library files (override)")
out(run(f"ls -la {HOME}/hipblaslt-override/library/ 2>/dev/null | head -20; du -sh {HOME}/hipblaslt-override 2>/dev/null"))
out("B1 DONE")
