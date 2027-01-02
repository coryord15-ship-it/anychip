import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
TL="~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
add("validateMIParameters source", run(f"find {TL} -name 'MatrixInstruction.py' -path '*Validators*' -exec cat {{}} \\; | head -n 150"))
add("smallest Equality files", run("find ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full -path '*Equality*' -name '*.yaml' -printf '%s %p\\n' | sort -n | head -n 8"))
add("gfx1103 dir listing", run("ls -R ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1103/ | head -n 60"))
add("template solution0 + problemtype full", run("""python3 - <<'PYEOF'
import yaml, json
d=yaml.safe_load(open('~/stage2-seed/template_gfx1103.yaml'))
open('~/stage2-seed/template_problemtype.txt','w').write(str(d[4]))
open('~/stage2-seed/template_solution0.txt','w').write(str(d[5][0]))
print('ProblemType:', json.dumps(d[4], default=str)[:3000])
s=d[5][0]
for k in sorted(s): print(k, '=', s[k])
print('section6:', d[6])
print('section7 len', len(d[7]), d[7][:4])
PYEOF"""))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobe_mi_equality.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBE", flush=True)
