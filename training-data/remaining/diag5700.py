import json, urllib.request, os
proxy = os.environ["HTTPS_PROXY"].rsplit(":",1)[0] + ":3130"
op = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy}))
script = r'''
echo "=== rocm-smi ==="; rocm-smi 2>&1 | head -30
echo "=== rocminfo gfx ==="; rocminfo 2>/dev/null | grep -iE "gfx|Name:" | head -20
echo "=== lspci vga ==="; lspci | grep -i vga
echo "=== dmesg amdgpu/pcie (last 60 matches) ==="; sudo -n dmesg 2>/dev/null | grep -iE "amdgpu|pcie|aer|gpu reset|ring|fault|iommu" | tail -60
echo "=== journal amdgpu last hour ==="; journalctl --since "-1h" --no-pager 2>/dev/null | grep -iE "amdgpu|drm|gpu" | tail -30
echo "=== done ==="
'''
req = urllib.request.Request("http://<tailscale-ip>:8799/submit", data=json.dumps({"script": script}).encode(), headers={"Content-Type": "application/json"})
print(op.open(req, timeout=20).read().decode()[:500])
