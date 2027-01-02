#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("grep -rn 'tidy-target\\|MIOPEN_USE_CLANG_TIDY\\|clang_tidy\\|CLANG_TIDY' ~/src/rocm-libraries/projects/miopen/cmake/*.cmake ~/src/rocm-libraries/projects/miopen/CMakeLists.txt 2>/dev/null | head -25; ls /opt/rocm/lib/llvm/bin/clang-tidy* /usr/bin/clang-tidy* 2>/dev/null; find /opt -name 'clang-tidy*' 2>/dev/null | head -3"))
print("[done] tidy2")
