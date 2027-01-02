import subprocess

BASH = r'''
echo "PIDFILE: $(cat ~/qtip-2026/server.pid 2>/dev/null)"
echo "PID ALIVE? $(ps -p $(cat ~/qtip-2026/server.pid 2>/dev/null) -o pid,cmd 2>/dev/null | tail -1)"
echo "HEALTH: $(curl -s --max-time 5 http://127.0.0.1:8080/health || echo NOANSWER)"
echo "8080: $(ss -tln 2>/dev/null | grep ':8080' || echo FREE)"
echo "LLAMA PROCS: $(pgrep -a -f llama-server || echo NONE)"
echo "=== pullback-reload log HEAD ==="
head -50 ~/qtip-2026/server-pullback-reload.log
echo "=== grep env/launch hints in reload log ==="
grep -iE "TENSILE|HIPBLASLT|HIP_VISIBLE|device|ggml|build" ~/qtip-2026/server-pullback-reload.log | head -20
echo "=== llama.cpp build dirs ==="
ls -d ~/src/llama.cpp/build* 2>/dev/null
for d in ~/src/llama.cpp/build*; do [ -x "$d/bin/llama-server" ] && echo "SERVER BIN: $d/bin/llama-server"; done
echo "=== model file ==="
ls -la ~/q1/models/qwen4-35b-a3b/ 2>/dev/null | head
echo "=== DONE ==="
'''
r = subprocess.run(['bash', '-c', BASH], capture_output=True, text=True, timeout=120)
print(r.stdout)
print(r.stderr[-1000:] if r.stderr else '')
