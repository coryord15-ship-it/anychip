import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
code = (
"import subprocess\n"
"def try_asm(assembler, mcpu):\n"
"    args = [assembler, '-x', 'assembler', '-target', 'amdgcn-amdhsa', '-mcpu='+mcpu, '-mwavefrontsize64', '-']\n"
"    r = subprocess.run(args, input=b'v_fma_f32 v20, v21, v22, v23', stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n"
"    print(assembler, mcpu, 'rc=', r.returncode, 'out=', r.stdout.decode()[:150].replace(chr(10),' | '))\n"
"try_asm('/opt/rocm/llvm/bin/clang++', 'gfx1310')\n"
"try_asm('/opt/rocm/llvm/bin/clang++', 'gfx1201')\n"
"try_asm('~/rocm-staging-root/bin/clang++', 'gfx1310')\n"
"try_asm('~/rocm-staging-root/bin/clang++', 'gfx1201')\n"
)
print("=== exact tryAssembler replication:", flush=True)
print(run(f"python3 -c \"{code}\"", timeout=120)[:1200], flush=True)
SP = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"
print("=== AssemblerPath across package:", flush=True)
print(run(f"grep -rn 'AssemblerPath' {SP} --include='*.py' | grep -v 'globalParameters\\[.AssemblerPath.\\]$\|tryAssembler' | head -12")[:1300], flush=True)
print("DONE_EXACT_PROBE", flush=True)
