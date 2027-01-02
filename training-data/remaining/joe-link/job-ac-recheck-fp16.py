import subprocess, time

CMD = '''cd ~/anychip/results/first-timer/20270102T014703Z/run-live && python3 -c "
import json,gzip,collections
rows=[]
for l in gzip.open('results.jsonl.gz','rt'):
    r=json.loads(l)
    if r.get('kind')!='cell' or r.get('status')!='ok': continue
    rows.append(r)
for f in ('fp16','fp32','bf16'):
    sel=[r for r in rows if r['format']==f and r.get('size')==2048]
    print(f,'size2048 rows:',len(sel))
    for r in sorted(sel,key=lambda x:-x.get('metric',0)):
        print('  ',r['cell_id'],r.get('metric'),r.get('metric_unit'),'layout=',(r.get('boundary') or {}).get('layout'),'run_path=',r.get('run_path'))
mx={}
for r in rows:
    k=(r['format'],r.get('size'))
    if r.get('metric'): mx[k]=max(mx.get(k,0),r['metric'])
print('fp16 2048 max:',mx.get(('fp16',2048)))
print('fp32 2048 max:',mx.get(('fp32',2048)))
print('bf16 2048 max:',mx.get(('bf16',2048)))
"'''

print("running verbatim via bash -lc; start:", time.strftime("%H:%M:%S"), flush=True)
p = subprocess.Popen(["bash", "-lc", CMD], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print("outer exit:", p.returncode, flush=True)
print("done", flush=True)
