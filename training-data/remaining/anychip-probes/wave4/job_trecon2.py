import subprocess
def sh(cmd, t=120):
    pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (pr.stdout + pr.stderr).strip()
D = '/mnt/nvme-stage/our-exl3/doors'
print(sh(f"grep -n '^def \\|^class ' {D}/doors_lib.py"), flush=True)
print(sh(f"find {D} -name 'manifest*' | head -40"), flush=True)
print(sh(f"ls {D}/glimmer/ | head -30"), flush=True)
print(sh(f"python3 -c \"import json; s=json.load(open('{D}/glimmer/sensitivity-map.json')); r=s['ranking']; print(type(r), len(r)); print(json.dumps(r[:3] if isinstance(r,list) else dict(list(r.items())[:3]), indent=1)[:900])\""), flush=True)
print(sh(f"sed -n '/def trellis/,/^def /p' {D}/doors_lib.py | head -60"), flush=True)
print("TRECON2_DONE", flush=True)
