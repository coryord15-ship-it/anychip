import json, os
p = os.path.expanduser('~/fp8-2000-run-out/why2_cap.json')
print(open(p).read() if os.path.exists(p) else 'MISSING')
print('DONE')
