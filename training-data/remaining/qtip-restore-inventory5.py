import subprocess

BASH = r'''
{
echo "--- mgr devices (no pin) ---"
~/src/llama.cpp/build-hip-mgr/bin/llama-bench --list-devices 2>&1 | head -8
echo "--- triple devices (no pin) ---"
~/src/llama.cpp/build-hip-triple/bin/llama-bench --list-devices 2>&1 | head -8
echo "--- hip1201 has llama-server? ---"
ls ~/src/llama.cpp/build-hip1201/bin/ | grep -E "^llama" | head
echo "--- qtip-2026/server.log device init (Dec 14 22:01 session) ---"
grep -m6 -E "ggml_cuda_init|Device 0|Device 1|ROCm" ~/qtip-2026/server.log
echo "--- scene-reload log device init ---"
grep -m6 -E "ggml_cuda_init|Device 0|Device 1|ROCm" ~/qtip-2026/server-scene-reload.log
echo "--- pullback-reload log device init ---"
grep -m6 -E "ggml_cuda_init|Device 0|Device 1|ROCm" ~/qtip-2026/server-pullback-reload.log
} 2>&1 | head -50
echo "=== DONE ==="
'''
r = subprocess.run(['bash', '-c', BASH], capture_output=True, text=True, timeout=240)
print(r.stdout)
print(r.stderr[-500:] if r.stderr else '')
