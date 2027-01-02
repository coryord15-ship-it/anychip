import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_recon.json")))
for k in ('rocm_smi', 'drm_cards', 'hwmon_map', 'sudo'):
    print(f"===== {k}\n{res.get(k)}")
for nm in ('gfx1201', 'gfx1010'):
    print(f"===== power_{nm}")
    for kk, vv in res.get(f'power_{nm}', {}).items():
        print(f"  {kk}: {str(vv)[:200]}")
