import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_layer3b.json")))
print("HIP BUILD:", res.get('hip_build'))
print("HIP RUN:", res.get('hip_run'))
print("HIP WALL:", res.get('hip_wall'))
for k, v in res['lanes'].items():
    if 'mismatch' in v:
        print(k, "mism", v['mismatch'], "exact", v['mismatch_exact'],
              {c: d['mismatch'] for c, d in v['by_class'].items() if d['mismatch']})
        for r in v['directed_mismatches'][:6]:
            print("   ", r)
    else:
        print(k, "WALL tail:", str(v.get('wall'))[-500:])
