import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
V="~/rocblas-gfx1010-build2/virtualenv/lib/python3.11/site-packages/Tensile/TensileCreateLibrary.py"
out.append("=== classic addFallback 996-1075 ===")
out.append(run(f"sed -n '996,1075p' {V}"))
print("HB fallback read", flush=True)
out.append("=== hipblaslt source TensileLogic refs ===")
out.append(run("grep -rn 'TensileLogic' ~/src/rocm-libraries-1010lt/projects/hipblaslt --include='*.cmake' --include='CMakeLists.txt' --include='*.py' 2>/dev/null | grep -v '/Tests/' | head -n 15 | cut -c1-300"))
out.append("=== smallest gfx1103 hipblaslt YAML ===")
out.append(run("D=$(find ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1103 -name '*.yaml' | head -n 1); echo DIRHEAD; ls ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1103/ | head; F=$(ls -S ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1103/*.yaml | tail -n 1); echo SMALLEST=$F; wc -c $F; head -n 40 $F"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/seed.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB10", flush=True)
