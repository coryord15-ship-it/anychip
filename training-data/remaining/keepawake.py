import json, urllib.request, os, sys, time
proxy = os.environ["HTTPS_PROXY"].rsplit(":",1)[0] + ":3130"
op = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy}))
script = r'''
BDF=$(lspci -D | grep -i "1002:731f" | awk '{print $1}')
echo "GPU BDF: $BDF"
for f in $BDF; do
  echo "before: control=$(cat /sys/bus/pci/devices/$f/power/control 2>/dev/null) runtime=$(cat /sys/bus/pci/devices/$f/power/runtime_status 2>/dev/null)"
  echo on | sudo -n tee /sys/bus/pci/devices/$f/power/control >/dev/null
  echo "after:  control=$(cat /sys/bus/pci/devices/$f/power/control 2>/dev/null) runtime=$(cat /sys/bus/pci/devices/$f/power/runtime_status 2>/dev/null)"
done
AUDIO=$(lspci -D | grep -i "1002:ab38" | awk '{print $1}')
for f in $AUDIO; do
  echo on | sudo -n tee /sys/bus/pci/devices/$f/power/control >/dev/null 2>&1
  echo "audio fn $f: control=$(cat /sys/bus/pci/devices/$f/power/control 2>/dev/null) runtime=$(cat /sys/bus/pci/devices/$f/power/runtime_status 2>/dev/null)"
done
echo "=== rocm-smi power ==="; rocm-smi --showpower 2>&1 | head -12
echo "=== dmesg pm evidence ==="; sudo -n dmesg 2>/dev/null | grep -iE "runtime|D3|aspm|suspend" | grep -iE "amdgpu|731f|pci" | tail -8
echo "=== done ==="
'''
req = urllib.request.Request("http://<tailscale-ip>:8799/submit", data=json.dumps({"script": script}).encode(), headers={"Content-Type": "application/json"})
resp = json.loads(op.open(req, timeout=20).read().decode())
jid = resp["job_id"]; print("job:", jid)
for i in range(10):
    time.sleep(4)
    r = urllib.request.Request(f"http://<tailscale-ip>:8799/status?id={jid}")
    d = json.loads(op.open(r, timeout=20).read().decode())
    if (d.get("status") or d.get("state")) not in ("running", None) or i == 9:
        print("keys:", list(d.keys()))
        print("status:", d.get("status") or d.get("state"))
        print(d.get("output") or d.get("log") or d.get("result") or "(no output field)")
        break
