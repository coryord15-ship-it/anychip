import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_power.json")))
for cap, row in res['cap_sweep'].items():
    for dt in ('e4m3', 'e5m2'):
        r = row[dt]
        print(f"cap {cap}: {dt} {r['tflops']:.1f} TF sclk {r['sclk_med']:.0f} pow {r['pow_med']:.0f} temp {r['temp_max']:.0f}")
