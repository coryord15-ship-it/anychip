#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=60); return (r.stdout+r.stderr).strip()
print(run("ls -la /opt/rocm/bin/clang* /opt/rocm/bin/hipcc; file /opt/rocm/bin/clang; ls /opt/rocm/lib/llvm/bin/clang* 2>/dev/null; which clang clang++ gcc cc as; ls -la /usr/bin/clang* /usr/bin/as 2>/dev/null; cat ~/src/rocm-libraries/projects/rocrand/cmake/HaveASMIncbin.cmake"))
print("[done] asmprobe")
