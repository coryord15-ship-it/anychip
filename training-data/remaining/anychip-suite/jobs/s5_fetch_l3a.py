import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_layer3a.json")))
print("GATE:", json.dumps(res['gate'], indent=1))
print("TRITON WALLS:")
for k, v in res['lanes'].items():
    if 'wall' in v:
        print(" ", k, "->", v['wall'][:400])
for fmt in ('E4M3FN', 'E4M3FNUZ', 'E5M2FNUZ'):
    v = res['lanes'][f'torch_gpu_{fmt}']
    print(f"== {fmt} by_class:", {c: d['mismatch'] for c, d in v['by_class'].items() if d['mismatch']})
    dm = v['directed_mismatches']
    print(f"   directed mismatches: {len(dm)}")
    for r in dm[:14]:
        print(f"   x={r['x']:.6g} class={r['class']} lane={r['lane']:#04x} expected={r['expected']:#04x}")
print("FP64 ARM:", res['fp64_source_arm'])
