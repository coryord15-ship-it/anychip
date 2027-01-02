import json, os
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/why2_w10.json')))
print(d['e4m3_2048x2048']['error'])
print('DONE')
