import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job39.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== logic dir listing ===")
emit(run("find ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010/ -maxdepth 3 | head -20"))
EDIT = r'''
import re, os
p = os.path.expanduser('~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')
src = open(p).read()
wg_pat = "    WorkGroup:\n    - 8\n    - 8\n    - 1"
nt_pat = "    NumThreads: 64"
print("wg occurrences:", src.count(wg_pat), "nt occurrences:", src.count(nt_pat))
assert src.count(wg_pat) == 3 and src.count(nt_pat) == 3
def make_replacer(pat, new, targets):
    state = {'i': 0}
    def f(m):
        state['i'] += 1
        return new if state['i'] in targets else m.group(0)
    return f
src = re.sub(re.escape(wg_pat), make_replacer(wg_pat, "    WorkGroup:\n    - 8\n    - 4\n    - 1", {1, 3}), src)
src = re.sub(re.escape(nt_pat), make_replacer(nt_pat, "    NumThreads: 32", {1, 3}), src)
print("after: wg[8,4,1] count:", src.count("    WorkGroup:\n    - 8\n    - 4\n    - 1"), "nt32 count:", src.count("    NumThreads: 32"))
os.makedirs(os.path.expanduser('~/stage9-proof/proof-seed'), exist_ok=True)
open(os.path.expanduser('~/stage9-proof/proof-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml'),'w').write(src)
print("proof seed v2 written", len(src))
'''
open(os.path.expanduser('~/stage9-proof/edit_seed2.py'),'w').write(EDIT)
emit(run("/usr/bin/python3 ~/stage9-proof/edit_seed2.py"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== create-library proof seed v2 ===")
emit(run("rm -rf ~/stage9-proof/lib-proof && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage9-proof/proof-seed ~/stage9-proof/lib-proof HIP > ~/stage9-proof/createlib-proof.log 2>&1; echo EXIT=$?; grep -cE 'error 3' ~/stage9-proof/createlib-proof.log; grep -E 'Total|Keep|Reject' ~/stage9-proof/createlib-proof.log | head -5; find ~/stage9-proof/lib-proof/library -type f", timeout=2900))
print("DONE_STAGE9_JOB39", flush=True)
