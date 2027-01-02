import subprocess
def run(cmd, timeout=900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
rc, out = run("mkdir -p ~/llvm-staging-install/amdgcn && ln -sfn ~/rocdevlib-staging-install/amdgcn/bitcode ~/llvm-staging-install/amdgcn/bitcode && ls ~/llvm-staging-install/amdgcn/bitcode/oclc_isa_version_1310.bc")
print("LINK:\n" + out[-200:], flush=True)
open("/tmp/t.cpp", "w").write("int main(){return 0;}\n")
rc, out = run("~/rocm-staging-root/bin/amdclang++ -xhip --offload-arch=gfx1310 /tmp/t.cpp -o /tmp/t.out")
print(f"PLAIN_PROBE_AFTER_FIX rc={rc} :: " + out[-200:], flush=True)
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
print("CFG4_RESULT:\n" + tail[:1000], flush=True)
print("DONE_FIX_DEVLIB_CFG", flush=True)
