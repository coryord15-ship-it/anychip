import subprocess
def run(cmd, timeout=900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
SRC = "~/src/llvm-project-staging/llvm"
BD = "~/src/llvm-staging-build"
run(f"mkdir -p {BD}", timeout=60)
cfg = (f"cd {BD} && timeout 800 cmake -S {SRC} -B {BD} -G Ninja "
       f"-DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=OFF "
       f"-DLLVM_ENABLE_PROJECTS='clang;lld' -DLLVM_TARGETS_TO_BUILD='AMDGPU;X86' "
       f"-DLLVM_OPTIMIZED_TABLEGEN=ON -DLLVM_PARALLEL_LINK_JOBS=4 "
       f"-DCMAKE_INSTALL_PREFIX=~/llvm-staging-install "
       f"> {BD}/configure.log 2>&1; echo CFG_RC=$?")
rc, out = run(cfg)
print(out[-200:], flush=True)
rc, tail = run(f"tail -5 {BD}/configure.log")
print("CFG_TAIL:\n" + tail[:600], flush=True)
print("DONE_LLVM_CFG", flush=True)
