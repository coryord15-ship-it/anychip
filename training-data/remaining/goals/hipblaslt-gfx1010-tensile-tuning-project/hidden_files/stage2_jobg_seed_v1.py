import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
os.makedirs(os.path.expanduser('~/hipblaslt-gfx1010-seed'), exist_ok=True)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
build = run("""python3 - <<'PYEOF'
import yaml
src='~/stage2-seed/template_gfx1103.yaml'
d=yaml.safe_load(open(src))
print('before header:', d[0], d[1], d[2], d[3])
d[0]={'MinimumRequiredVersion': '5.0.0'}
d[1]='gfx1010'
d[2]='gfx1010'
d[3]=['Device 731f']
for s in d[5]:
    s['ISA']=[10,1,0]
    s['MatrixInstruction']=[]
    s['EnableMatrixInstruction']=False
out='~/hipblaslt-gfx1010-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml'
yaml.safe_dump(d, open(out,'w'), default_flow_style=False, width=1000000, sort_keys=False)
import os; print('wrote', out, os.path.getsize(out), 'solutions', len(d[5]))
PYEOF""")
print(build, flush=True)
val = run(f"cd ~/hipblaslt-1010-build/device-library && {ENV} -m tensilelite logic ~/hipblaslt-gfx1010-seed --architecture gfx1010 --use-bundled-known-bugs --check-all -v 2 2>&1 | tail -n 60")
open(os.path.expanduser('~/stage2-seed/jobg_seed_v1_validation.txt'),'w').write(build + "\n===== VALIDATION =====\n" + val)
print(val[-6500:])
print("DONE_STAGE2_JOBG", flush=True)
