import subprocess
r = subprocess.run('ps aux | grep -E "llama-cl[i]|job.p[y]" | head -8; nvidia-smi 2>/dev/null | head -2; rocm-smi --showmeminfo vram 2>/dev/null | grep -E "GPU|Used" | head -8', shell=True, capture_output=True, text=True)
print(r.stdout[-1200:], r.stderr[-200:])
print('DONE')
