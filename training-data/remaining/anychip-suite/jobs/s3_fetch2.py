import os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import json
l2 = json.load(open(os.path.expanduser('~/battery-out/s3_layer2.json')))
bf = l2['bitflip']
for fam, d in bf.items():
    worst = max(d.items(), key=lambda kv: kv[1]['catastrophic_gt10x_share'])
    print(f"BITFLIP {fam}: worst {worst[0]} cat {worst[1]['catastrophic_gt10x_share']:.3f} "
          f"med {worst[1]['median_rel']:.3g} nonfinite {worst[1]['nonfinite_share']:.3f}", flush=True)
print("E8M0:", json.dumps({k: (round(v['catastrophic_gt10x_share'],3), round(v['large_2_10x_share'],3), round(v['median_rel'],3)) for k, v in bf['MX_E8M0_scale'].items()}), flush=True)
print("NVFP4BLK:", json.dumps({k: (round(v['catastrophic_gt10x_share'],3), round(v['median_rel'],3)) for k, v in bf['NVFP4_block_scale_E4M3'].items()}), flush=True)
g = bf['NVFP4_global_scale_FP32']
print("NVFP4GLOB:", json.dumps({k: (round(g[k]['catastrophic_gt10x_share'],3), round(g[k]['median_rel'],2), round(g[k]['nonfinite_share'],3)) for k in ('bit30','bit29','bit28','bit23','bit22','bit0')}), flush=True)
for fam in ('bare_E3M2','bare_E2M3','bare_E2M1','bare_E1M2','MXFP8_E4M3_elements'):
    d = bf[fam]
    print(fam, json.dumps({k: round(v['catastrophic_gt10x_share'],3) for k, v in d.items()}), flush=True)
print("SELFCHECK nvfp4:", json.dumps(l2['ref_selfcheck']['nvfp4']), flush=True)
print("T1 top_share:", l2['storage']['T1_blk10']['MXFP4']['top_share_of_energy'], flush=True)
