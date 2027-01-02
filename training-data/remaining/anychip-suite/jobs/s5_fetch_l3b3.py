import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_layer3b2.json")))
for k in ('hip_sat_E4M3FN', 'hip_sat_E5M2'):
    v = res['lanes'][k]
    print(f"== {k}: mism {v['mismatch']} exact {v['mismatch_exact']}")
    print("   by_class:", {c: d['mismatch'] for c, d in v['by_class'].items() if d['mismatch']})
    for r in v['directed_mismatches'][:8]:
        print(f"   x={r['x']:.6g} class={r['class']} lane={r['lane']:#04x} expected={r['expected']:#04x}")
