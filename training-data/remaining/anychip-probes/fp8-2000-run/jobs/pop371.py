import json, os
p = os.path.expanduser('~/fp8-2000-run-out/edge_gpu1.json')
R = json.load(open(p))
for k in ('371', '427'):
    R.pop(k, None)
json.dump(R, open(p, 'w'), indent=1)
print('popped; keys now:', len(R))
