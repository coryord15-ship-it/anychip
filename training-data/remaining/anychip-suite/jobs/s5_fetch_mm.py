import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_mm.json")))
for k in ('worst_ROCm0', 'worst_Vulkan0', 'worst_CPU', 'worst_torch_scaled_mm'):
    print(k, res.get(k))
for nm, r in res['per_tensor'].items():
    ts = r.get('torch_scaled_mm', {})
    print(f"{nm}: torch max_abs={ts.get('max_abs')} rel={ts.get('rel_l2')} wall={ts.get('wall')}")
    print(f"   vulkan rel={r['Vulkan0']['rel_l2']:.2e} rocm rel={r['ROCm0']['rel_l2']:.2e} cpu rel={r['CPU']['rel_l2']:.2e}")
