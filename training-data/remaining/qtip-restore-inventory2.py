import subprocess

BASH = r'''
echo "=== PROCS ==="
pgrep -a -f llama || echo "no llama procs"
pgrep -a -f blender || echo "no blender procs"
echo "=== PORT 8080 ==="
ss -tlnp 2>/dev/null | grep ":8080" || echo "8080 free"
echo "=== HEALTH ==="
curl -s --max-time 5 http://127.0.0.1:8080/health || echo "NO ANSWER"
echo
echo "=== PID FILES ==="
find ~ -maxdepth 4 -name "server.pid" 2>/dev/null | while read f; do echo "$f -> $(cat $f 2>/dev/null)"; done
echo "=== qtip-vulkan-launch.sh ==="
cat ~/qtip-vulkan-launch.sh 2>/dev/null
echo "=== ls qtip-2026 ==="
ls -la ~/qtip-2026/ 2>/dev/null | head -30
echo "=== tail qtip-restore.log ==="
tail -30 ~/qtip-restore.log 2>/dev/null
echo "=== tail qtip-server.log ==="
tail -15 ~/qtip-server.log 2>/dev/null
echo "=== candidate launch scripts anywhere ==="
ls ~/*qtip* ~/*launch* 2>/dev/null
grep -rl "llama-server" ~ --include="*.sh" --max-count=1 2>/dev/null | head -10
echo "=== DONE ==="
'''
r = subprocess.run(['bash', '-c', BASH], capture_output=True, text=True, timeout=120)
print(r.stdout)
print(r.stderr[-1000:] if r.stderr else '')
