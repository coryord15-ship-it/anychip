import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job51.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
EDIT = r'''
import re, os
p = os.path.expanduser('~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')
src = open(p).read()
TT = "    ThreadTile:\n    - 1\n    - 1"
print("TT[1,1] before:", src.count(TT))
src = src.replace(TT, "    ThreadTile:\n    - 2\n    - 2")
print("TT[2,2] after:", src.count("    ThreadTile:\n    - 2\n    - 2"))
WG = "    WorkGroup:\n    - 8\n    - 8\n    - 1"
print("WG[8,8,1] before:", src.count(WG))
state = {'i': 0}
def f(m):
    state['i'] += 1
    if state['i'] == 1:
        return "    WorkGroup:\n    - 16\n    - 4\n    - 1"
    return m.group(0)
src = re.sub(re.escape(WG), f, src)
print("WG[16,4,1] after:", src.count("    WorkGroup:\n    - 16\n    - 4\n    - 1"))
d = os.path.expanduser('~/stage9-proof/proof-seed5')
os.makedirs(d, exist_ok=True)
open(os.path.join(d, 'gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml'), 'w').write(src)
print("proof seed v5 written", len(src))
'''
open(os.path.expanduser('~/stage9-proof/edit_seed6.py'),'w').write(EDIT)
emit(run("/usr/bin/python3 ~/stage9-proof/edit_seed6.py"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== create-library proof seed v5 ===")
emit(run("rm -rf ~/stage9-proof/lib-proof5 && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage9-proof/proof-seed5 ~/stage9-proof/lib-proof5 HIP > ~/stage9-proof/createlib-proof5.log 2>&1; echo EXIT=$?; grep -cE 'error 3|FATAL|Error with Assembling' ~/stage9-proof/createlib-proof5.log; find ~/stage9-proof/lib-proof5/library -type f 2>/dev/null; ls ~/stage9-proof/lib-proof5/build_tmp/*/assembly/*.o 2>/dev/null | wc -l", timeout=2900))
print("DONE_STAGE9_JOB51", flush=True)
