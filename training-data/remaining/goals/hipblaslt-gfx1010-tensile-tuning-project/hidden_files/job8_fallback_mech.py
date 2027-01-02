import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
TL="~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
out.append("=== TensileLite py modules ===")
out.append(run(f"ls {TL}/*.py | head -n 50"))
out.append("=== fallback in TensileLite (non-test) ===")
out.append(run(f"grep -rn -i 'fallback' {TL} --include='*.py' | grep -vi test | head -n 25 | cut -c1-250"))
print("HB tl done", flush=True)
out.append("=== classic Tensile fallback in rocblas venv ===")
out.append(run("ls ~/rocblas-gfx1010-build2/virtualenv/lib/python3.11/site-packages/Tensile/ 2>/dev/null | head -n 20; grep -rn -i 'fallback' ~/rocblas-gfx1010-build2/virtualenv/lib/python3.11/site-packages/Tensile/TensileCreateLibrary.py 2>/dev/null | head -n 15 | cut -c1-250"))
out.append("=== hipblaslt build logic-named files ===")
out.append(run("find ~/hipblaslt-1010-build -iname '*logic*' | head -n 30"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/fallback_mech.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB8", flush=True)
