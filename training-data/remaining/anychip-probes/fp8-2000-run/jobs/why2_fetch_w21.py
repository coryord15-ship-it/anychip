import json, os, re
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/why2_w21.json')))
for line in d['raw'].splitlines():
    if 'per_gemm_us' in line or 'FAIL' in line: print(line)
print('DONE')
