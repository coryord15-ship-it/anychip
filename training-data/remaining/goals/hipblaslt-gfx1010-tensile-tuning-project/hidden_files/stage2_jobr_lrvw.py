import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
add("calLRVW 5960-6050", run("sed -n '5960,6050p' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Solution.py"))
add("vector width fields in seed", run("grep -n 'VectorWidth\\|LocalReadVectorWidth' ~/hipblaslt-gfx1010-seed/*.yaml | head -n 40"))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobr_lrvw.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBR", flush=True)
