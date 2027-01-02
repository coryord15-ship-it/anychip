import json, urllib.request, os, time
proxy = os.environ["HTTPS_PROXY"].rsplit(":",1)[0] + ":3130"
op = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy}))
script = r'''
import subprocess, glob, os
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
print(sh("lspci -D | grep -iE '1002:731f|1002:ab38'"))
for dev in sorted(glob.glob("/sys/bus/pci/devices/*")):
    try:
        ven = open(dev + "/vendor").read().strip()
        did = open(dev + "/device").read().strip()
    except Exception:
        continue
    if ven == "0x1002" and did in ("0x731f", "0xab38"):
        def rd(p):
            try: return open(dev + p).read().strip()
            except Exception as e: return "?"
        print(os.path.basename(dev), did, "before: control=" + rd("/power/control"), "runtime=" + rd("/power/runtime_status"))
        print(sh(f"echo on | sudo -n tee {dev}/power/control"))
        print(os.path.basename(dev), did, "after:  control=" + rd("/power/control"), "runtime=" + rd("/power/runtime_status"))
print("=== rocm-smi ===")
print(sh("rocm-smi 2>&1 | head -14"))
print("=== dmesg pm evidence ===")
print(sh("sudo -n dmesg 2>/dev/null | grep -iE 'amdgpu|aspm|D3' | tail -10"))
print("=== done ===")
'''
req = urllib.request.Request("http://<tailscale-ip>:8799/submit", data=json.dumps({"script": script}).encode(), headers={"Content-Type": "application/json"})
resp = json.loads(op.open(req, timeout=20).read().decode())
jid = resp["job_id"]; print("job:", jid)
for i in range(12):
    time.sleep(4)
    r = urllib.request.Request(f"http://<tailscale-ip>:8799/status?id={jid}")
    d = json.loads(op.open(r, timeout=20).read().decode())
    if d.get("state") != "running" or i == 11:
        print("state:", d.get("state"))
        print(d.get("output_tail") or "(empty)")
        break
