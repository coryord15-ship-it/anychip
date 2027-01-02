import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
out.append("=== classic Tensile fallback grep ===")
out.append(run("grep -rn -i 'fallback' ~/rocblas-gfx1010-build2/virtualenv/lib/python3.11/site-packages/Tensile/TensileCreateLibrary.py 2>/dev/null | head -n 8 | cut -c1-220; ls ~/rocblas-gfx1010-build2/virtualenv/lib/python3.11/site-packages/Tensile/ 2>/dev/null | head -n 8"))
out.append("=== hipblaslt build *logic* files ===")
out.append(run("find ~/hipblaslt-1010-build -iname '*logic*' | head -n 15"))
print("HB mid", flush=True)
NM="~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/nonMFMA_legacy"
out.append("=== nonMFMA_legacy ===")
out.append(run(f"ls -la {NM}/; for f in {NM}/*.yaml; do echo FILE $f; head -n 45 \"$f\"; done"))
out.append("=== gfx1010/navi10 in TensileLite ===")
out.append(run("grep -rn 'gfx1010\\|navi10' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/*.py ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/logic/*.py 2>/dev/null | head -n 25 | cut -c1-250"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/arch_nonmfma.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB9", flush=True)
