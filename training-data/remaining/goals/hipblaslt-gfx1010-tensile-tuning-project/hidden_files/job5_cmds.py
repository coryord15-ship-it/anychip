import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
out.append("=== r1-build1.log head 40 ===")
out.append(run("head -n 40 ~/r1-build1.log"))
out.append("=== rocblas build2 TensileCreateLibrary cmd ===")
out.append(run("grep -rn 'TensileCreateLibrary' ~/rocblas-gfx1010-build2 --include='build.make' --include='*.cmake' --include='Makefile' 2>/dev/null | head -n 8 | cut -c1-600"))
print("HB rocblas cmd done", flush=True)
out.append("=== hipblaslt build generator + TensileLogic refs ===")
out.append(run("grep -m2 'CMAKE_GENERATOR:' ~/hipblaslt-1010-build/CMakeCache.txt; grep -rn 'TensileLogic' ~/hipblaslt-1010-build/build.ninja 2>/dev/null | head -n 5 | cut -c1-800; ls ~/hipblaslt-1010-build | head -n 20"))
out.append("=== TensileLogic parse_arguments ===")
out.append(run("sed -n '1,120p' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/logic/parse_arguments.py"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/commands.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB5", flush=True)
