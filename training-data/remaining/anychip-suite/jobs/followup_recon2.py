import json, os, subprocess

def sh(cmd, t=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (r.stdout + r.stderr).strip()

print("=== settle_rig.cpp lines 24-52 (dense + FB1 structs) ===")
print(sh("sed -n '24,52p' ~/battery-out/settle/settle_rig.cpp"))
print("=== followup_rig.json (at ~/battery-out/) ===")
p = os.path.expanduser("~/battery-out/followup_rig.json")
d = json.load(open(p))
d.pop("arms", None)
print(json.dumps(d))
print("ARMS:")
for a in json.load(open(p))["arms"]:
    print(a)
print("=== device-only assembly: ds_load / v_wmma counts ===")
print(sh("cd ~/battery-out/followup && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 --cuda-device-only -S followup_rig.cpp -o followup_rig.s 2>&1 | head -5; grep -c 'ds_load' followup_rig.s; grep -c 'v_wmma' followup_rig.s; grep -o 'ds_load_[a-z0-9]*' followup_rig.s | sort | uniq -c"))
