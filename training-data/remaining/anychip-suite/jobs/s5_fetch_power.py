import json, os
p = os.path.expanduser("~/battery-out/s5_power.json")
res = json.load(open(p))
print("keys:", list(res.keys()))
for k in ('cap_sweep', 'clock_variance', 'overdrive', 'cap_step',
          'fan_throttle', 'fan_burst_variance', 'cap_flip_rankings',
          'lane_profiles', 'clock_hash', 'final_state'):
    if k in res:
        print(f"== {k}: {str(res[k])[:600]}")
