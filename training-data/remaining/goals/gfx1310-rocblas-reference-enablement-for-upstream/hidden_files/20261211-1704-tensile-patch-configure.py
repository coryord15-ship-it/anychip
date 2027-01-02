import subprocess
def run(cmd, timeout=900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
rc, f = run("find ~/src/rocm-libraries-1310 -name 'TensileSupportedArchitectures.cmake' | head -3")
print("FILE:\n" + f, flush=True)
path = f.split("\n")[0].strip()
rc, view = run(f"sed -n '80,125p' {path}")
print("VIEW:\n" + view[:1400], flush=True)
patch = f'''
p = "{path}"
s = open(p).read()
import re
# add gfx1310 right after gfx1251 / gfx1250 entries wherever they appear as list items
subs = [
  ("gfx1251", "gfx1251;gfx1310"),
  ("gfx1250-strict", "gfx1250-strict;gfx1310-strict"),
]
for a, b in subs:
    if a in s and "gfx1310" not in s.split(a)[1].split("\\n")[0]:
        s = s.replace(a, b, 1)
        print("patched after", a)
    else:
        print("skip", a)
open(p, "w").write(s)
print("gfx1310 mentions now:", s.count("gfx1310"))
'''
rc, out = run("python3 << 'PYEOF'\n" + patch + "\nPYEOF", timeout=120)
print("PATCH:\n" + out[-400:], flush=True)
BD = "~/src/rocblas-gfx1310-build"
ROOT = "~/rocm-staging-root"
run(f"rm -rf {BD} && mkdir -p {BD}", timeout=120)
cfg = (f"cd {BD} && export PATH={ROOT}/bin:$PATH && "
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
rc, tail = run(f"grep -aiE 'error|unsupported|fatal' {BD}/configure.log | head -6; echo ---TAIL---; tail -6 {BD}/configure.log")
print("CFG5_RESULT:\n" + tail[:1100], flush=True)
print("DONE_TENSILE_PATCH_CFG", flush=True)
