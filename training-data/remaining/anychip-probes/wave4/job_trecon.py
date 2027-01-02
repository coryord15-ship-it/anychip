import subprocess, os, json
def sh(cmd, t=120):
    pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (pr.stdout + pr.stderr).strip()
D = '/mnt/nvme-stage/our-exl3/doors'
print(sh(f"sed -n 1,120p {D}/doors_lib.py"), flush=True)
print(sh(f"ls -la /mnt/nvme-stage/our-exl3/codebook/ | head -20"), flush=True)
print(sh(f"python3 -c \"import json; m=json.load(open('{D}/glimmer/manifest-0.json')); print(type(m)); print(json.dumps(m, indent=1)[:1500])\""), flush=True)
print(sh(f"python3 -c \"import json; s=json.load(open('{D}/glimmer/sensitivity-map.json')); print(type(s)); ks=list(s)[:5] if isinstance(s,dict) else len(s); print(ks); import itertools; print(json.dumps(s if not isinstance(s,dict) else dict(itertools.islice(s.items(),3)), indent=1)[:1200])\""), flush=True)
print(sh(f"ls {D}/glimmer/shadow/parts/ | head -8; ls {D}/glimmer/shadow/parts/ | wc -l"), flush=True)
print(sh(f"ls /mnt/nvme-stage/our-exl3/doors/shadow/parts/ | head -5; python3 -c \"import json; m=json.load(open('{D}/shadow/manifest-0.json')); print(json.dumps(m, indent=1)[:800])\""), flush=True)
print(sh("ls ~/wave4-llama/src/gguf-py/gguf/ 2>/dev/null | head; python3 -c \"import numpy; print('numpy ok')\""), flush=True)
print("TRECON_DONE", flush=True)
