import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job41.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== ThreadTile list text, all solutions ===")
emit(run("grep -n '    ThreadTile:' -A 2 ~/stage7-fp16-seed/*.yaml"))
EDIT = r'''
import re, os
p = os.path.expanduser('~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')
src = open(p).read()
pat = "    ThreadTile:\n    - 1\n    - 1"
print("TT[1,1] occurrences:", src.count(pat))
state = {'i': 0}
def f(m):
    state['i'] += 1
    if state['i'] == 1:
        return "    ThreadTile:\n    - 2\n    - 1"
    if state['i'] == 2:
        return "    ThreadTile:\n    - 1\n    - 2"
    return m.group(0)
src2 = re.sub(re.escape(pat), f, src)
print("TT[2,1]:", src2.count("    ThreadTile:\n    - 2\n    - 1"), "TT[1,2]:", src2.count("    ThreadTile:\n    - 1\n    - 2"))
open(os.path.expanduser('~/stage9-proof/proof-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml'),'w').write(src2)
print("proof seed v3 written", len(src2))
'''
open(os.path.expanduser('~/stage9-proof/edit_seed3.py'),'w').write(EDIT)
emit(run("/usr/bin/python3 ~/stage9-proof/edit_seed3.py"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== create-library proof seed v3 ===")
emit(run("rm -rf ~/stage9-proof/lib-proof && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage9-proof/proof-seed ~/stage9-proof/lib-proof HIP > ~/stage9-proof/createlib-proof.log 2>&1; echo EXIT=$?; grep -cE 'error 3' ~/stage9-proof/createlib-proof.log; ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/*.s 2>/dev/null | wc -l; find ~/stage9-proof/lib-proof/library -type f", timeout=2900))
print("DONE_STAGE9_JOB41", flush=True)
