import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job45.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
EDIT = r'''
import re, os
p = os.path.expanduser('~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')
lines = open(p).read().split('\n')
# find solution block starts: lines that are exactly "- - 1LDSBuffer: 0" style (solution entries begin with "  - " at indent 2 under the solutions list)
# The file structure: [header..., problemtype dict, [sol1, sol2, sol3]] as a YAML list printed in flow? Use the known line anchors from greps:
# sol boundaries by '    DepthU:' occurrences at solution starts is unreliable; instead split on lines equal to "  - 1LDSBuffer: 0" or starting "  - "
starts = [i for i, l in enumerate(lines) if l.startswith('  - ')]
print("block starts:", starts[:10], "total lines:", len(lines))
# solutions are the LAST three top-level entries? print context of first starts
for s in starts[:6]:
    print(s, lines[s][:60])
'''
open(os.path.expanduser('~/stage9-proof/edit_seed4.py'),'w').write(EDIT)
emit(run("/usr/bin/python3 ~/stage9-proof/edit_seed4.py"))
print("DONE_STAGE9_JOB45", flush=True)
