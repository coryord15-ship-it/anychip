#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("FIND", run("find /opt ~ -name 'fmt-config.cmake' -o -name 'fmtConfig.cmake' 2>/dev/null | head; ls /usr/include/fmt 2>/dev/null | head -3; grep -rn 'find_package(fmt\\|find_package( fmt' ~/src/rocm-libraries/projects/rocsolver/CMakeLists.txt ~/src/rocm-libraries/projects/rocsolver/library/CMakeLists.txt 2>/dev/null | head; grep -n 'EMBED_FMT\\|add_subdirectory.*fmt\\|FetchContent' ~/src/rocm-libraries/projects/rocsolver/CMakeLists.txt | head"))
print("LOGCTX", run("grep -B8 'fmtConfig' ~/hollow-libs/rocsolver-build.log | head -30"))
print("[done] fmtprobe")
