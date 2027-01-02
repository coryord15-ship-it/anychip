#!/usr/bin/env python3
import subprocess
def run(c,t=900):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("INSTALL_DIR", run("find ~/miopen-gfx1010-install -maxdepth 2 | head -30; ls -la ~/miopen-gfx1010-install/lib/ 2>/dev/null | head"))
print("INST_ERR", run("grep -m3 -B3 -A8 'CMake Error\\|error:' ~/hollow-libs/miopen-build.log | tail -40"))
print("REINSTALL", run("cmake --install ~/miopen-gfx1010-build 2>&1 | tail -15; echo RC=$?; ls -la ~/miopen-gfx1010-install/lib/libMIOpen* 2>/dev/null; du -sh ~/miopen-gfx1010-install"))
print("[done] miopen-inst")
