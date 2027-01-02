import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
os.makedirs(os.path.expanduser('~/stage1-survey'), exist_ok=True)
def run(cmd, timeout=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr
out = []
out.append("=== KEY DIRS ===")
out.append(run("ls -d ~/src/rocm-libraries-1010lt ~/src/rocm-libraries ~/hipblaslt-1010-build ~/hipblaslt-gfx1010-install ~/rocblas-gfx1010-install 2>&1"))
print("HB dirs done", flush=True)
out.append("=== HIPBLASLT TOP ===")
out.append(run("ls ~/src/rocm-libraries-1010lt/projects/hipblaslt/"))
out.append("=== TENSILE-RELATED PATHS (hipblaslt, depth4) ===")
out.append(run("find ~/src/rocm-libraries-1010lt/projects/hipblaslt -maxdepth 4 -iname '*tensile*' | head -n 60"))
print("HB tensile paths done", flush=True)
out.append("=== TUNING/BENCH FILES ===")
out.append(run("find ~/src/rocm-libraries-1010lt/projects/hipblaslt -type f \\( -iname '*tuning*' -o -iname '*TensileCreate*' -o -iname '*Benchmark*' \\) | head -n 80"))
out.append("=== MD DOCS depth2 ===")
out.append(run("find ~/src/rocm-libraries-1010lt/projects/hipblaslt -maxdepth 2 -iname '*.md' | head -n 40"))
print("HB docs done", flush=True)
out.append("=== ROCBLAS INSTALL LIBRARY ===")
out.append(run("ls ~/rocblas-gfx1010-install/lib/rocblas/library/ 2>/dev/null | head -n 30; du -sh ~/rocblas-gfx1010-install/lib/rocblas/library/ 2>/dev/null"))
out.append("=== ROCBLAS SOURCE asm_full (pristine tree) ===")
out.append(run("ls ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/ 2>/dev/null; echo ---; ls ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/navi10/ 2>/dev/null | head -n 30"))
txt = "\n".join(out)
open(os.path.expanduser('~/stage1-survey/structure.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB1", flush=True)
