import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_power2.json")))
print("keys:", list(res.keys()))
for k in ('overdrive', 'cap_step', 'fan_throttle', 'fan_burst_variance',
          'cap_flip_rankings', 'lane_profiles', 'clock_hash', 'final_state'):
    if k in res:
        print(f"== {k}: {str(res[k])[:900]}")
