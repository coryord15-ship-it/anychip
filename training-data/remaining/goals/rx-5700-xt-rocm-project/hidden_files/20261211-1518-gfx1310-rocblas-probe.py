import subprocess, os
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
    except Exception as e:
        return -1, f"ERR {e}"
rc, tree = run("cd ~/src/rocm-libraries && git log --oneline -1 && git status --porcelain | head -3")
print("TREE: " + tree[:300], flush=True)
rc, g1 = run("grep -rln 'gfx1310' ~/src/rocm-libraries/projects/rocblas/ 2>/dev/null | head -6")
print("ROCBLAS_FILES_MENTIONING_GFX1310:\n" + (g1 if g1 else "(none)"), flush=True)
rc, g2 = run("grep -rln 'gfx1310' ~/src/rocm-libraries/shared/ ~/src/rocm-libraries/projects/hipblaslt/ 2>/dev/null | head -6")
print("SHARED_HIPBLASLT_GFX1310:\n" + (g2 if g2 else "(none)"), flush=True)
rc, cc = run("/opt/rocm-7.2.4/llvm/bin/clang --version 2>/dev/null | head -1; ls -d /usr/lib/llvm-*/bin/llc 2>/dev/null")
print("CLANG_CENSUS: " + cc[:300], flush=True)
for llc in ["/opt/rocm-7.2.4/llvm/bin/llc"] + [l for l in run("ls /usr/lib/llvm-*/bin/llc 2>/dev/null")[1].split("\n") if l]:
    rc, n = run(f"'{llc}' -march=amdgcn -mcpu=help 2>&1 | grep -c 'gfx13'")
    print(f"GFX13_TARGETS_IN {llc}: {n}", flush=True)
BD = "~/rocblas-gfx1310-probe-build"
run(f"rm -rf {BD} && mkdir -p {BD}")
cfg = (f"cd {BD} && timeout 1100 /opt/rocm-7.2.4/bin/cmake "
       f"-S ~/src/rocm-libraries/projects/rocblas -B {BD} "
       f"-DCMAKE_CXX_COMPILER=/opt/rocm-7.2.4/bin/amdclang++ -DCMAKE_C_COMPILER=/opt/rocm-7.2.4/bin/amdclang "
       f"-DCMAKE_PREFIX_PATH=/opt/rocm-7.2.4 -DGPU_TARGETS=gfx1310 -DCMAKE_BUILD_TYPE=Release "
       f"> {BD}/configure.log 2>&1; echo CONFIGURE_RC=$?")
rc, out = run(cfg, timeout=1250)
print(out[-200:], flush=True)
rc, tail = run(f"grep -aiE 'error|gfx1310|unknown|not supported|no such' {BD}/configure.log | head -12")
print("CONFIGURE_KEY_LINES:\n" + (tail if tail else "(no key lines)"), flush=True)
rc, tail2 = run(f"tail -6 {BD}/configure.log")
print("CONFIGURE_TAIL:\n" + tail2[:700], flush=True)
print("DONE_GFX1310_PROBE", flush=True)
