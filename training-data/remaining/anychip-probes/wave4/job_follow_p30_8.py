import subprocess, threading, time, os, json, urllib.request, concurrent.futures as cf
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
HOME=os.path.expanduser("~")
OUT=os.path.join(HOME,"wave4-results-follow-p30"); os.makedirs(OUT,exist_ok=True)
jf=open(OUT+'/results.jsonl','w')
def emit(row):
    jf.write(json.dumps(row)+'\n'); jf.flush()
    print('[%s] %s'%(time.strftime('%H:%M:%S'),str(row)[:800]),flush=True)
BIN=os.path.expanduser('~/wave4-llama/build/bin')
Q3='/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
ENV=dict(os.environ, ROCR_VISIBLE_DEVICES='0', TENSILE_AUTO_GSU_ALGO='1')
def vram():
    pr=subprocess.run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i used | head -1",shell=True,capture_output=True,text=True,env=dict(os.environ))
    return pr.stdout.strip()[:200]
emit({'phase':'vram_baseline','vram':vram()})
PORT=18099
def http(path, payload=None, t=600):
    req=urllib.request.Request(f'http://127.0.0.1:{PORT}{path}',
        data=json.dumps(payload).encode() if payload else None,
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=t) as r:
        return json.loads(r.read().decode())
PROMPT=("The city of New Amsterdam was founded in 1624 at the southern tip of Manhattan Island. "
        "It served as the seat of the colonial government in New Netherland territory. "
        "The city grew slowly, trading furs and provisions with the Lenape people. ")*3
par=8
srv=subprocess.Popen([BIN+'/llama-server','-m',Q3,'-ngl','99','-c','8192','--parallel',str(par),'--port',str(PORT),'--host','127.0.0.1'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV)
try:
    ok=False
    for _ in range(120):
        time.sleep(2)
        try:
            http('/health',None,5); ok=True; break
        except Exception: pass
    emit({'phase':'p30_server','parallel':par,'up':ok})
    if ok:
        def one(i):
            t0=time.time()
            r=http('/completion',{'prompt':PROMPT,'n_predict':128,'temperature':0.0,'seed':100+i})
            wall=time.time()-t0
            tm=r.get('timings',{})
            return {'i':i,'wall_s':round(wall,2),'tg_tps':tm.get('predicted_per_second'),'n_predicted':tm.get('predicted_n'),'prompt_n':tm.get('prompt_n')}
        t0=time.time()
        with cf.ThreadPoolExecutor(max_workers=par) as ex:
            res=list(ex.map(one, range(par)))
        total_wall=time.time()-t0
        toks=sum(r['n_predicted'] or 0 for r in res)
        emit({'phase':'p30','parallel':par,'sessions':res,'total_wall_s':round(total_wall,2),
              'aggregate_tps':round(toks/total_wall,2) if total_wall else None})
finally:
    srv.terminate()
    try: srv.wait(timeout=30)
    except Exception: srv.kill()
    time.sleep(3)
emit({'phase':'vram_after_p30','vram':vram()})
jf.close(); print('P30_8 DONE',flush=True); _stop=True
