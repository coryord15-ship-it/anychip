import subprocess

BASH = r'''
{
echo "PIDFILE=[$(cat ~/qtip-2026/server.pid 2>/dev/null)]"
echo "HEALTH=[$(curl -s --max-time 5 http://127.0.0.1:8080/health || echo NOANSWER)]"
echo "--- build-hip1201 tree ---"
ls -la ~/src/llama.cpp/build-hip1201/ 2>/dev/null | head
ls -la ~/src/llama.cpp/build-hip1201/bin/ 2>/dev/null | head -20
echo "--- build-hip-b8x2 bin ---"
ls ~/src/llama.cpp/build-hip-b8x2/bin/ 2>/dev/null | head
echo "--- all llama-server binaries by mtime ---"
find ~/src/llama.cpp -maxdepth 3 -name "llama-server" -printf "%T@ %p\n" 2>/dev/null | sort -rn | head -8
echo "--- hip1201 binary device list ---"
HIP_VISIBLE_DEVICES=0 ~/src/llama.cpp/build-hip1201/bin/llama-bench --list-devices 2>&1 | head -15
echo "--- override dir ---"
ls ~/hipblaslt-override 2>/dev/null | head -5
} 2>&1 | head -60
echo "=== DONE ==="
'''
r = subprocess.run(['bash', '-c', BASH], capture_output=True, text=True, timeout=180)
print(r.stdout)
print(r.stderr[-500:] if r.stderr else '')
