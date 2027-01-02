import json, os
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/why2_w27w29.json')))
print('fresh_solo', d['w27'].get('fresh_solo'))
for k, v in d['w29'].items():
    print(k, v)
print('DONE')
