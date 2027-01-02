import subprocess
def run(cmd, timeout=900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
rc, out = run("mkdir -p ~/tools && cd ~/tools && (test -d cmake-3.31.6-linux-x86_64 || (curl -sL -o cmake.tgz https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-linux-x86_64.tar.gz && tar xzf cmake.tgz)) && ~/tools/cmake-3.31.6-linux-x86_64/bin/cmake --version | head -1", timeout=600)
print("CMAKE31: " + out[-200:], flush=True)
SRC = "~/src/llvm-project-staging/llvm"
BD = "~/src/llvm-staging-build"
CM = "~/tools/cmake-3.31.6-linux-x86_64/bin/cmake"
cfg = (f"cd {BD} && timeout 800 {CM} -S {SRC} -B {BD} -G Ninja "
       f"-DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=OFF "
       f"-DLLVM_ENABLE_PROJECTS='clang;lld' -DLLVM_TARGETS_TO_BUILD='AMDGPU;X86' "
       f"-DLLVM_OPTIMIZED_TABLEGEN=ON -DLLVM_PARALLEL_LINK_JOBS=4 "
       f"-DCMAKE_INSTALL_PREFIX=~/llvm-staging-install "
       f"> {BD}/configure.log 2>&1; echo CFG_RC=$?")
rc, out = run(cfg)
print(out[-200:], flush=True)
rc, tail = run(f"tail -5 {BD}/configure.log")
print("CFG_TAIL:\n" + tail[:600], flush=True)
print("DONE_LLVM_CFG2", flush=True)
