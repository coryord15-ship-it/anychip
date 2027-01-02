import subprocess, time

CMD = '''cd ~/anychip/results/first-timer/20270102T014703Z/run-live && python3 -c "
import json,gzip,collections
best=collections.defaultdict(lambda:(0,None))
for l in gzip.open('results.jsonl.gz','rt'):
    r=json.loads(l)
    if r.get('kind')!='cell' or r.get('status')!='ok' or not r.get('metric'): continue
    k=(r['format'],r.get('size'))
    if r['metric']>best[k][0]: best[k]=(r['metric'],r.get('layout'))
for (f,s),(m,lay) in sorted(best.items()): print(f,s,lay,round(m,3),'TFLOP/s')
t=json.load(open('emulation-todo.json')); print('emulation-todo:',str(t)[:600])"'''

print("running verbatim via bash -lc; start:", time.strftime("%H:%M:%S"), flush=True)
p = subprocess.Popen(["bash", "-lc", CMD], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print("outer exit:", p.returncode, flush=True)
print("done", flush=True)
