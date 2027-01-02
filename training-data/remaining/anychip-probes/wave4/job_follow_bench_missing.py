import subprocess, threading, time, os, json
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
HOME=os.path.expanduser("~")
OUT=os.path.join(HOME,"wave4-results-follow-needle"); os.makedirs(OUT,exist_ok=True)
jf=open(OUT+'/bench_missing.jsonl','w')
def emit(row):
    jf.write(json.dumps(row)+'\n'); jf.flush()
    print('[%s] %s'%(time.strftime('%H:%M:%S'),str(row)[:700]),flush=True)
BIN=os.path.expanduser('~/wave4-llama/build/bin')
MODEL='/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
def run(cmd,t=1200):
    t0=time.time()
    try:
        pr=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=t)
        return pr.returncode, pr.stdout+"\n"+pr.stderr, round(time.time()-t0,1)
    except subprocess.TimeoutExpired as e:
        return -99,'TIMEOUT',round(time.time()-t0,1)
def vram():
    rc,out,_=run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'GPU\\[0\\]'",60)
    return out.strip()[:250]
emit({'phase':'vram_baseline','vram':vram()})
rc,out,secs=run(f"ROCR_VISIBLE_DEVICES=0 {BIN}/llama-bench -m {MODEL} -ngl 99 -p 32768 -n 128 -fa 1 -ctk q4_0 -ctv q4_0")
rows=[l for l in out.splitlines() if '|' in l and ('pp' in l or 'tg' in l)]
emit({'phase':'p21_q4_0_p32768','rc':rc,'secs':secs,'rows':rows,'tail':out[-400:] if rc!=0 else ''})
emit({'phase':'vram_after','vram':vram()})
jf.close(); print('BENCH_MISSING DONE',flush=True); _stop=True
