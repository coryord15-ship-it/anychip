import subprocess, time

CMD = '''cd /tmp/ac-dbg && ls && python3 -c "
import json,glob
for f in glob.glob('**/results.jsonl',recursive=True)+glob.glob('results*.jsonl'):
    for l in open(f):
        r=json.loads(l); print({k:r.get(k) for k in ('cell_id','family','format','layout','status','mode','median_ms','time_ms','tflops','verified','reason') if k in r} or list(r)[:15])
    break"'''

print("running verbatim via bash -lc; start:", time.strftime("%H:%M:%S"), flush=True)
p = subprocess.Popen(["bash", "-lc", CMD], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print("outer exit:", p.returncode, flush=True)
print("done", flush=True)
