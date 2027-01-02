import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_recon2.json")))
for k in ('build_dirs', 'build_static_bin', 'static_devices', 'vk_dev', 'fan_card1'):
    print(f"===== {k}\n{str(res.get(k))[:1800]}")
print("===== rocm_smi_surface (power/clocks part)")
s = str(res.get('rocm_smi_surface'))
i = s.find('===') 
print(s[300:1800])
