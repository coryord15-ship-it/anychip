#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("OPTS", run("grep -n 'option(' ~/src/rocm-libraries/projects/miopen/CMakeLists.txt | head -40"))
print("DEPS_ON_BOX", run("ls /usr/include/sqlite3.h /usr/include/nlohmann/json.hpp /usr/include/eigen3/Eigen/Core 2>/dev/null; find /opt/rocm -maxdepth 4 -iname '*eigen*' -o -maxdepth 4 -iname '*nlohmann*' -o -maxdepth 4 -iname '*frugally*' 2>/dev/null | head; ls /opt/rocm/lib/cmake/ 2>/dev/null | head -40; python3 -c 'import sqlite3; print(sqlite3.sqlite_version)'"))
print("[done] miopen-recon2")
