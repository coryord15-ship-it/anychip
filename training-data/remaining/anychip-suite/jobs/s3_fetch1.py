import json, os
r = json.load(open(os.path.expanduser('~/battery-out/s3_ntwhy.json')))
print("HWMON:", r.get('hwmon_path'), "DEV:", r.get('torch_device_name'), flush=True)
for dn in ('FP16', 'BF16'):
    for arm in ('single_NT', 'loop_NT'):
        print(dn, arm, "clock:", r[dn][arm].get('clock'), flush=True)
l2 = json.load(open(os.path.expanduser('~/battery-out/s3_layer2.json')))
print("BOUNDARY cpu E4M3FN:", json.dumps(l2['boundary_probe']['cpu']['E4M3FN']), flush=True)
print("BOUNDARY cuda E4M3FNUZ:", json.dumps(l2['boundary_probe']['cuda']['E4M3FNUZ']), flush=True)
print("BOUNDARY cpu E4M3FNUZ:", json.dumps(l2['boundary_probe']['cpu']['E4M3FNUZ']), flush=True)
print("BOUNDARY cuda E5M2FNUZ:", json.dumps(l2['boundary_probe']['cuda']['E5M2FNUZ']), flush=True)
print("BOUNDARY cpu E5M2FNUZ:", json.dumps(l2['boundary_probe']['cpu']['E5M2FNUZ']), flush=True)
bf = l2['bitflip']
import numpy as np
for fam, d in bf.items():
    worst = max(d.items(), key=lambda kv: kv[1]['catastrophic_gt10x_share'])
    print(f"BITFLIP {fam}: worst {worst[0]} cat {worst[1]['catastrophic_gt10x_share']:.3f} "
          f"med {worst[1]['median_rel']:.3g} nonfinite {worst[1]['nonfinite_share']:.3f}", flush=True)
print("E8M0 scale flips:", json.dumps({k: (round(v['catastrophic_gt10x_share'],3), round(v['median_rel'],3)) for k, v in bf['MX_E8M0_scale'].items()}), flush=True)
print("NVFP4 blk scale worst:", json.dumps({k: round(v['catastrophic_gt10x_share'],3) for k, v in bf['NVFP4_block_scale_E4M3'].items()}), flush=True)
g = bf['NVFP4_global_scale_FP32']
print("NVFP4 global scale exp bits:", json.dumps({k: (round(g[k]['catastrophic_gt10x_share'],3), round(g[k]['median_rel'],2)) for k in ('bit30','bit29','bit23','bit0')}), flush=True)
for fam in ('bare_E3M2','bare_E2M3','bare_E2M1','bare_E1M2'):
    d = bf[fam]
    print(fam, json.dumps({k: round(v['catastrophic_gt10x_share'],3) for k, v in d.items()}), flush=True)
