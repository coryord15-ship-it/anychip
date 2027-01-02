import subprocess
r = subprocess.run('pkill -9 -f llama-cli; pkill -9 -f "20270101-114657-why2-w30/job.py"; sleep 2; ps aux | grep -E "llama-cli|why2-w30" | grep -v grep | head -5; echo KILLED', shell=True, capture_output=True, text=True)
print(r.stdout, r.stderr)
print('DONE')
