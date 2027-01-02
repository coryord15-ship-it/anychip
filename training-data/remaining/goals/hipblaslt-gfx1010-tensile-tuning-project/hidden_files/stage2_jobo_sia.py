import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
add("Solution.py 3490-3545", run("sed -n '3490,3545p' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Solution.py"))
add("SIA keys in template solution", run("grep -n 'SIA' ~/stage2-seed/template_gfx1103.yaml | head -n 30"))
add("grep SIA definitions", run("grep -rn 'SIA2\\|SIA3' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/*.py ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Common/ValidParameters.py 2>/dev/null | head -n 40"))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobo_sia.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBO", flush=True)
