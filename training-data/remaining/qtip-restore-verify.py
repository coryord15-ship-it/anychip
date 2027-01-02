import subprocess

BASH = r'''
PID=$(cat ~/qtip-2026/server.pid)
echo "pidfile: $PID"
echo "alive: $(ps -p $PID -o pid,etime,cmd --no-headers 2>/dev/null || echo DEAD)"
echo "health: $(curl -s --max-time 5 http://127.0.0.1:8080/health || echo NOANSWER)"
echo "models: $(curl -s --max-time 5 http://127.0.0.1:8080/v1/models | head -c 200)"
echo "estab conns for pid: $(ss -tpn 2>/dev/null | grep "pid=$PID," | grep ESTAB | wc -l)"
echo "GPU0 used: $(rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\[0\]' | grep Used)"
'''
r = subprocess.run(['bash', '-c', BASH], capture_output=True, text=True, timeout=60)
print(r.stdout)
print(r.stderr[-500:] if r.stderr else '')
