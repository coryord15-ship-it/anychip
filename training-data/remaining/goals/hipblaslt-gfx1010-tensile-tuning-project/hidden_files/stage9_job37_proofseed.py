import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job37.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== SS logic file format (worktree) ===")
emit(run("ls ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010/; for f in ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010/*.yaml; do echo \"--- $f\"; head -8 \"$f\"; grep -n 'ProblemSizes' \"$f\" | head -2; done"))
emit("=== build proof seed: sol1+sol3 WorkGroup [8,8,1]->[8,4,1], NumThreads 64->32 ===")
EDIT = r'''
import re, os
src = open(os.path.expanduser('~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')).read()
# split into header (up to first solution) and solution blocks: solutions start with "- - " at top level? blocks begin with "  - " pattern used by this file: find occurrences of "\n  - 1LDSBuffer" style starts
parts = src.split("\n  - ")
print("segments:", len(parts))
out = [parts[0]]
for i, blk in enumerate(parts[1:], 1):
    if i in (1, 3):
        blk2, n1 = re.subn(r'(    WorkGroup:\n    - 8\n    - )8(\n    - 1)', r'\g<1>4\g<2>', blk, count=1)
        blk3, n2 = re.subn(r'(    NumThreads: )64', r'\g<1>32', blk2, count=1)
        print("sol", i, "wg edits:", n1, "nt edits:", n2)
        out.append(blk3)
    else:
        out.append(blk)
res = "\n  - ".join(out)
os.makedirs(os.path.expanduser('~/stage9-proof/proof-seed'), exist_ok=True)
open(os.path.expanduser('~/stage9-proof/proof-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml'),'w').write(res)
print("proof seed written", len(res))
'''
import os as _os
_os.makedirs(_os.path.expanduser('~/stage9-proof'), exist_ok=True)
open(_os.path.expanduser('~/stage9-proof/edit_seed.py'),'w').write(EDIT)
emit(run("/usr/bin/python3 ~/stage9-proof/edit_seed.py"))
emit(run("grep -n 'WorkGroup:' -A 3 ~/stage9-proof/proof-seed/*.yaml | head -20; grep -n 'NumThreads' ~/stage9-proof/proof-seed/*.yaml"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== create-library proof seed ===")
emit(run("rm -rf ~/stage9-proof/lib-proof && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage9-proof/proof-seed ~/stage9-proof/lib-proof HIP > ~/stage9-proof/createlib-proof.log 2>&1; echo EXIT=$?; grep -E 'Total|Keep|Reject|error 3|FATAL' ~/stage9-proof/createlib-proof.log | head -10; find ~/stage9-proof/lib-proof -type f | head -20", timeout=2900))
print("DONE_STAGE9_JOB37", flush=True)
