#!/usr/bin/env python3
import subprocess, time
def run(c,t=900):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("SRC_DB", run("find ~/src/rocm-libraries/projects/miopen -name 'gfx900_56.db.txt' 2>/dev/null | head; ls ~/miopen-gfx1010-build/share/miopen/db/ 2>/dev/null | head; grep -rn 'gfx900_56\\|share/miopen/db' ~/miopen-gfx1010-build/cmake_install.cmake | head -5; cd ~/miopen-gfx1010-build && make help 2>/dev/null | grep -i -E 'db|find' | head -20"))
print("GEN", run("cd ~/miopen-gfx1010-build && nice -n 10 cmake --build . -j8 --target miopen_db 2>&1 | tail -5; ls share/miopen/db/ 2>/dev/null | head -5", t=1800))
print("[done] miopen-db")
