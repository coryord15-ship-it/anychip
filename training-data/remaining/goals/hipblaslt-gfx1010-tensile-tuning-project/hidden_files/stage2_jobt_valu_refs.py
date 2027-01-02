import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
add("reject line v4", run("grep -n 'reject:' ~/stage2-seed/jobs_seed_v4.txt | head; grep -n 'totalVectors' ~/stage2-seed/jobs_seed_v4.txt | head"))
add("setGlobalReadVectorWidth 1880-1935", run("sed -n '1880,1935p' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Solution.py"))
add("non-MI YAMLs in tensilelite tree", run("grep -rln 'EnableMatrixInstruction: false' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/ 2>/dev/null | head -n 15"))
add("MatrixInstruction empty in tests", run("grep -rln 'MatrixInstruction: \\[\\]' ~/src/rocm-libraries-1010lt/projects/hipblaslt/ 2>/dev/null | head -n 15"))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobt_valu_refs.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBT", flush=True)
