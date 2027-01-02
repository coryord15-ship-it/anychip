import json, os
p = os.path.expanduser('~/fp8-2000-run-out/why2_w30.json')
if os.path.exists(p):
    d = json.load(open(p))
    for k, v in d.items():
        print(k, 'rc=', v['rc'], 'wall=', v['wall_s'])
        print('   tail:', v['tail'][-220:])
else:
    print('MISSING - job may still be running')
print('DONE')
