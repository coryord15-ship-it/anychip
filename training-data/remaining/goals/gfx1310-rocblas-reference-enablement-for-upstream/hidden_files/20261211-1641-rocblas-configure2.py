import subprocess, os
def run(cmd, timeout=900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
ROOT = "~/rocm-staging-root"
setup = f"""
set -e
rm -rf {ROOT}
mkdir -p {ROOT}/bin {ROOT}/amdgcn
for f in ~/llvm-staging-install/bin/*; do ln -s "$f" {ROOT}/bin/; done
for f in /opt/rocm-7.2.4/bin/*; do b=$(basename "$f"); [ -e {ROOT}/bin/$b ] || ln -s "$f" {ROOT}/bin/$b; done
ln -s /opt/rocm-7.2.4/include {ROOT}/include
ln -s /opt/rocm-7.2.4/lib {ROOT}/lib
ln -s /opt/rocm-7.2.4/share {ROOT}/share 2>/dev/null || true
ln -s ~/rocdevlib-staging-install/amdgcn/bitcode {ROOT}/amdgcn/bitcode
ls {ROOT}/bin/amdclang++ {ROOT}/amdgcn/bitcode/oclc_isa_version_1310.bc
"""
rc, out = run(setup, timeout=300)
print("MERGED_ROOT:\n" + out[-300:], flush=True)
BD = "~/src/rocblas-gfx1310-build"
run(f"rm -rf {BD} && mkdir -p {BD}", timeout=120)
cfg = (f"cd {BD} && export PATH={ROOT}/bin:$PATH && "
       f"export ROCM_DEVICE_LIB_PATH={ROOT}/amdgcn/bitcode && "
       f"timeout 850 ~/tools/cmake-3.31.6-linux-x86_64/bin/cmake "
       f"-S ~/src/rocm-libraries/projects/rocblas -B {BD} -G Ninja "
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
rc, tail = run(f"grep -aiE 'error|unsupported|fatal' {BD}/configure.log | head -8; echo ---TAIL---; tail -6 {BD}/configure.log")
print("CFG2_RESULT:\n" + tail[:1000], flush=True)
print("DONE_ROCBLAS_CFG2", flush=True)
