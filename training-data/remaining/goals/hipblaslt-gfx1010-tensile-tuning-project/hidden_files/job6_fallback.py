import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
L="~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic"
out.append("=== rocblas Logic top level ===")
out.append(run(f"ls {L}/; echo ---; for d in {L}/*/; do echo \"$d $(find $d -name '*.yaml' | wc -l)\"; done"))
out.append("=== fallback in r1-build1.log ===")
out.append(run("grep -i 'fallback' ~/r1-build1.log | head -n 10; grep -c 'fallback' ~/r1-build1.log"))
out.append("=== build2 generated gfx1010 manifest ===")
out.append(run("find ~/rocblas-gfx1010-build2 -name 'TensileManifest.txt' | head -n 3; find ~/rocblas-gfx1010-build2 -path '*library/gfx1010*' -name '*.txt' | head -n 5"))
print("HB mid", flush=True)
out.append("=== hipblaslt ninja TensileLogic ===")
out.append(run("grep -a 'TensileLogic' ~/hipblaslt-1010-build/build.ninja | head -n 4 | cut -c1-500"))
out.append("=== TensileLogic args defaults ===")
out.append(run("grep -n 'add_argument\\|default=' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/logic/parse_arguments.py | head -n 40"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/fallback.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB6", flush=True)
