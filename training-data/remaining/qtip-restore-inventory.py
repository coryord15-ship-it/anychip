import subprocess

BASH = r'''
echo "=== DATE ==="; date
echo "=== LLAMA PROCESSES ==="
pgrep -a -f llama-server || echo "no llama-server process"
echo "=== BLENDER PROCESSES ==="
pgrep -a -f blender || echo "no blender process"
echo "=== OTHER GPU-ISH PROCESSES ==="
ps aux | grep -E "llama|blender|ggml-rpc" | grep -v grep || echo "none"
echo "=== PORT 8080 ==="
ss -tlnp 2>/dev/null | grep -E ":8080" || echo "nothing listening on 8080"
echo "=== QTIP HEALTH ==="
curl -s --max-time 5 http://127.0.0.1:8080/health || echo "health: NO ANSWER"
echo
echo "=== server.pid files ==="
find ~ -maxdepth 3 -name "server.pid" 2>/dev/null | while read f; do echo "$f -> $(cat $f 2>/dev/null)"; done
echo "=== LAUNCH SCRIPTS IN HOME ==="
ls -la ~/*.sh 2>/dev/null
ls -la ~/qtip* 2>/dev/null
echo "=== HOME TOP LEVEL ==="
ls ~/
echo "=== GPU VRAM (rocm-smi) ==="
rocm-smi --showmeminfo vram 2>/dev/null | head -40
echo "=== GPU PROCS (rocm-smi) ==="
rocm-smi --showpids 2>/dev/null | head -30
echo "=== DRM power control ==="
for f in /sys/class/drm/card*/device/power/control; do echo "$f: $(cat $f 2>/dev/null)"; done
echo "=== INVENTORY DONE ==="
'''

r = subprocess.run(['bash', '-c', BASH], capture_output=True, text=True, timeout=120)
print(r.stdout)
print(r.stderr[-2000:] if r.stderr else '')
