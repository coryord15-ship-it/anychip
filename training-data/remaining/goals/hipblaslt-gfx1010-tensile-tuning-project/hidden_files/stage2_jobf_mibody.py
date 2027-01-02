import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
add("validateMIParameters body", run("F=$(find ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite -name 'MatrixInstruction.py' -path '*Validators*' | head -n1); echo $F; L=$(grep -n 'def validateMIParameters' $F | cut -d: -f1); echo LINE=$L; sed -n \"${L},$((L+110))p\" $F"))
add("solution MI-related keys", run("""python3 - <<'PYEOF'
import ast
s=ast.literal_eval(open('~/stage2-seed/template_solution0.txt').read())
for k in sorted(s):
    kl=k.lower()
    if 'matrix' in kl or 'mi' in kl and 'min' not in kl or 'name' in kl or 'isa' in kl or 'wave' in kl or 'threadtile' in kl or 'workgroup' in kl or 'macrotile' in kl or 'depthu' in kl or 'valid' in kl or 'index' in kl or 'xdl' in kl or 'wmma' in kl or 'mfma' in kl:
        print(k,'=',s[k])
print('---name-ish---')
for k in sorted(s):
    if 'ame' in k: print(k,'=',s[k])
PYEOF"""))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobf_mibody.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBF", flush=True)
