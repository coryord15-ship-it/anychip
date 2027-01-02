import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job47.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
EDIT = r'''
import os
p = os.path.expanduser('~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')
lines = open(p).read().split('\n')
starts = [i for i, l in enumerate(lines) if l.startswith('  - 1LDSBuffer: 0')]
print("sol2/sol3 starts (0-indexed):", starts)
assert len(starts) == 2, starts
s2, s3 = starts
sol1 = lines[94:s2]       # line 95 is index 94
sol2 = lines[s2:s3]
tail_start = 736          # line 737 is index 736
sol3 = lines[s3:tail_start]
print("block sizes:", len(sol1), len(sol2), len(sol3), "tail from:", tail_start, lines[tail_start][:30])
out = lines[:94] + sol2 + lines[tail_start:]
os.makedirs(os.path.expanduser('~/stage9-proof/seed-sol2'), exist_ok=True)
open(os.path.expanduser('~/stage9-proof/seed-sol2/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml'),'w').write('\n'.join(out))
print("seed-sol2 written", len(out))
'''
open(os.path.expanduser('~/stage9-proof/edit_seed5.py'),'w').write(EDIT)
emit(run("/usr/bin/python3 ~/stage9-proof/edit_seed5.py"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== create-library seed-sol2 ===")
emit(run("rm -rf ~/stage9-proof/lib-sol2 && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage9-proof/seed-sol2 ~/stage9-proof/lib-sol2 HIP > ~/stage9-proof/createlib-sol2.log 2>&1; echo EXIT=$?; grep -cE 'error 3|FATAL' ~/stage9-proof/createlib-sol2.log; find ~/stage9-proof/lib-sol2/library -type f 2>/dev/null; ls ~/stage9-proof/lib-sol2/build_tmp/*/assembly/*.o 2>/dev/null | wc -l", timeout=2900))
print("DONE_STAGE9_JOB47", flush=True)
