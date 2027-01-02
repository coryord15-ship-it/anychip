import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
TL="~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
out.append("=== logic/ module files ===")
out.append(run(f"ls {TL}/logic/ {TL}/bin/"))
out.append("=== logic/run.py lines 180-260 ===")
out.append(run(f"sed -n '180,260p' {TL}/logic/run.py"))
print("HB run.py done", flush=True)
out.append("=== rocblas fallback logic sources ===")
out.append(run("find ~/src/rocm-libraries/projects/rocblas/library -iname '*fallback*' | head -n 30"))
out.append("=== r1 build logs in home ===")
out.append(run("ls -la ~/r1*.log ~/rocblas-gfx1010-build2/CMakeCache.txt 2>/dev/null | head; grep -m5 -n 'TensileCreateLibrary\\|generate-fallback\\|Fallback' ~/r1-build1.log 2>/dev/null | head"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/logic_run.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB4", flush=True)
