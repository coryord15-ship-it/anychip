import json, os, re
p = os.path.expanduser('~/fp8-2000-run-out/layout_log.json')
R = json.load(open(p))
# samples only hold 3 lines; rerun parsing is not possible — instead print what we have fully
for mode, v in R.items():
    print(mode, 'lines:', v['n_log_lines'])
    for s in v['sample']:
        print('   ', s[:300])
