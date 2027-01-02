import subprocess
def run(cmd, timeout=900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
rc, out = run("cd ~/src/rocm-libraries && (git worktree list | grep -q rocm-libraries-1310 || git worktree add ~/src/rocm-libraries-1310 HEAD 2>&1 | tail -1); git -C ~/src/rocm-libraries-1310 rev-parse --short HEAD", timeout=600)
print("WORKTREE:\n" + out[-250:], flush=True)
patch = r'''
import re
p = "~/src/rocm-libraries-1310/projects/rocblas/CMakeLists.txt"
s = open(p).read()
for name in ["TARGET_LIST_ROCM_7.1", "TARGET_LIST_ROCM_7.13", "TARGET_LIST_ROCM_10.2", "TARGET_LIST_ROCM_10.4"]:
    pat = re.compile(r'(set\(\s*' + name + r'\s+"[^"]*gfx1201)(?="\))')
    s2, n = pat.subn(r'\1;gfx1310', s, count=1)
    print(name, "patched" if n else "NOT FOUND")
    s = s2
open(p, "w").write(s)
'''
rc, out = run("python3 -c " + repr(patch).replace("'", "'\\''") if False else "python3 << 'PYEOF'\n" + patch + "\nPYEOF", timeout=120)
print("PATCH:\n" + out[-400:], flush=True)
rc, diff = run("git -C ~/src/rocm-libraries-1310 diff --stat; git -C ~/src/rocm-libraries-1310 diff | head -30", timeout=120)
print("DIFF:\n" + diff[:700], flush=True)
BD = "~/src/rocblas-gfx1310-build"
ROOT = "~/rocm-staging-root"
run(f"rm -rf {BD} && mkdir -p {BD}", timeout=120)
cfg = (f"cd {BD} && export PATH={ROOT}/bin:$PATH && "
       f"export ROCM_DEVICE_LIB_PATH={ROOT}/amdgcn/bitcode && "
       f"timeout 850 ~/tools/cmake-3.31.6-linux-x86_64/bin/cmake "
       f"-S ~/src/rocm-libraries-1310/projects/rocblas -B {BD} -G Ninja "
       f"-DCMAKE_BUILD_TYPE=Release "
       f"-DCMAKE_CXX_COMPILER={ROOT}/bin/amdclang++ "
       f"-DCMAKE_C_COMPILER={ROOT}/bin/amdclang "
       f"-DGPU_TARGETS=gfx1310 -DROCM_PATH={ROOT} "
       f"-DCMAKE_PREFIX_PATH='{ROOT};~/llvm-staging-install;/opt/rocm-7.2.4' "
       f"-DCMAKE_INSTALL_PREFIX=~/rocblas-gfx1310-install "
       f"-DTensile_CODE_OBJECT_VERSION=V5 "
       f"> {BD}/configure.log 2>&1; echo CFG_RC=$?")
rc, out = run(cfg)
print(out[-200:], flush=True)
rc, tail = run(f"grep -aiE 'error|unsupported|fatal|warning.*target' {BD}/configure.log | head -8; echo ---TAIL---; tail -6 {BD}/configure.log")
print("CFG3_RESULT:\n" + tail[:1000], flush=True)
print("DONE_PATCH_CFG", flush=True)
