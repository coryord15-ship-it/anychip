import subprocess
def run(cmd, timeout=900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
rc, bins = run("ls ~/llvm-staging-install/bin/ | grep -iE 'amdclang|clang\\+\\+|hipcc' | head -6")
print("STAGING_BINS:\n" + bins, flush=True)
BD = "~/src/rocblas-gfx1310-build"
run(f"mkdir -p {BD}", timeout=60)
env = ("export PATH=~/llvm-staging-install/bin:$PATH; "
       "export ROCM_DEVICE_LIB_PATH=~/rocdevlib-staging-install/amdgcn/bitcode; ")
cfg = (f"cd {BD} && {env} timeout 850 ~/tools/cmake-3.31.6-linux-x86_64/bin/cmake "
       f"-S ~/src/rocm-libraries/projects/rocblas -B {BD} -G Ninja "
       f"-DCMAKE_BUILD_TYPE=Release "
       f"-DCMAKE_CXX_COMPILER=~/llvm-staging-install/bin/clang++ "
       f"-DCMAKE_C_COMPILER=~/llvm-staging-install/bin/clang "
       f"-DGPU_TARGETS=gfx1310 -DROCM_PATH=/opt/rocm-7.2.4 "
       f"-DCMAKE_PREFIX_PATH='~/llvm-staging-install;/opt/rocm-7.2.4' "
       f"-DCMAKE_INSTALL_PREFIX=~/rocblas-gfx1310-install "
       f"-DTensile_CODE_OBJECT_VERSION=V5 "
       f"> {BD}/configure.log 2>&1; echo CFG_RC=$?")
rc, out = run(cfg)
print(out[-200:], flush=True)
rc, tail = run(f"grep -aiE 'error|unsupported|fatal' {BD}/configure.log | head -8; echo ---TAIL---; tail -5 {BD}/configure.log")
print("CFG_RESULT:\n" + tail[:900], flush=True)
print("DONE_ROCBLAS_CFG", flush=True)
