import subprocess, threading, time, os, json, re, urllib.request
_stop=False
def heartbeat():
    t0=time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()
HOME=os.path.expanduser("~")
BIN=os.path.expanduser('~/wave4-llama/build/bin')
MODEL='/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
CODE='ZEPHYR-4815'
NEEDLE=f"The special passcode for the archive is {CODE}."
QUESTION="\n\nQuestion: What is the special passcode for the archive? Answer with the code only.\nAnswer:"
SENTENCES=[
 "The river flows quietly through the valley in the early morning light.",
 "A small garden behind the library is tended by volunteers every spring.",
 "The train arrives at the station shortly after sunrise each weekday.",
 "She kept a notebook of recipes gathered from neighbours and friends.",
 "The old lighthouse has guided ships along this coast for a century.",
 "Farmers bring their produce to the market square on Saturday mornings.",
 "The workshop repairs bicycles, clocks, and other household machines.",
 "Children walk to school along the path beside the stone wall.",
]
ENV=dict(os.environ, ROCR_VISIBLE_DEVICES='0')
PORT=18098
_srv=None
def tok_start():
    global _srv
    _srv=subprocess.Popen([BIN+'/llama-server','-m',MODEL,'-ngl','0','-c','2048','--port',str(PORT),'--host','127.0.0.1'],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ))
    for _ in range(90):
        time.sleep(2)
        try:
            req=urllib.request.Request(f'http://127.0.0.1:{PORT}/health')
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status==200: return True
        except Exception: pass
    return False
def tok_stop():
    global _srv
    if _srv:
        _srv.terminate()
        try: _srv.wait(timeout=30)
        except Exception: _srv.kill()
        _srv=None
    time.sleep(2)
def ntok(s):
    req=urllib.request.Request(f'http://127.0.0.1:{PORT}/tokenize',
        data=json.dumps({'content':s,'add_special':False}).encode(),
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return len(json.loads(r.read().decode())['tokens'])

SENT_TOK=[]; Q_TOK=0; NEEDLE_TOK=0
def tok_init():
    global SENT_TOK, Q_TOK, NEEDLE_TOK
    SENT_TOK=[ntok(s+' ') for s in SENTENCES]
    Q_TOK=ntok(QUESTION); NEEDLE_TOK=ntok(NEEDLE+' ')

def build_prompt(target_tokens, depth_frac):
    budget=target_tokens-NEEDLE_TOK-Q_TOK
    parts=[]; used=0; i=0; needle_at=int(budget*depth_frac); inserted=False
    while used<budget:
        if not inserted and used>=needle_at:
            parts.append(NEEDLE); inserted=True
        s=SENTENCES[i%len(SENTENCES)]; parts.append(s); used+=SENT_TOK[i%len(SENTENCES)]; i+=1
    if not inserted: parts.append(NEEDLE)
    prompt=' '.join(parts)+QUESTION
    # exact adjust: tokenize full prompt, trim/add filler sentences before QUESTION
    for _ in range(60):
        pt=ntok(prompt)
        if abs(pt-target_tokens)<=40: return prompt, pt
        body=prompt[:-len(QUESTION)]
        if pt>target_tokens:
            # drop last filler sentence
            idx=body.rfind('. ',0)
            # find start of last sentence: split on '. ' boundaries approx: remove last sentence chunk
            chunks=body.split('. ')
            if len(chunks)<=3: return prompt, pt
            body='.'.join([])  # placeholder never used
            body=' '.join([]) 
            # simpler: rebuild body from chunks minus last
            body='.'.join(chunks[:-1])+'.'
            # the above corrupts spacing slightly; acceptable filler, retokenized next loop
            prompt=body+QUESTION
        else:
            s=SENTENCES[i%len(SENTENCES)]; i+=1
            prompt=body+' '+s+QUESTION
    return prompt, ntok(prompt)

def extract_gen(stdout):
    tail=stdout
    if '... (truncated)' in tail:
        tail=tail.split('... (truncated)',1)[1]
    elif 'Answer:' in tail:
        tail=tail.rsplit('Answer:',1)[1]
    if '\n[ Prompt:' in tail:
        tail=tail.split('\n[ Prompt:',1)[0]
    return tail.strip()

def run_cli(prompt, ctx, ctk, n=16, t=1800):
    cmd=[BIN+'/llama-cli','-m',MODEL,'-p',prompt,'-n',str(n),'-c',str(ctx),'-ngl','99','-fa','1',
         '--cache-type-k',ctk,'--cache-type-v',ctk,'--temp','0','--seed','42',
         '--no-display-prompt','--reasoning-budget','0','-st','--simple-io']
    t0=time.time()
    try:
        pr=subprocess.run(cmd,capture_output=True,text=True,timeout=t,env=ENV)
        return pr.returncode, extract_gen(pr.stdout), pr.stdout, round(time.time()-t0,1)
    except subprocess.TimeoutExpired as e:
        return -99,'','TIMEOUT',round(time.time()-t0,1)

def vram():
    pr=subprocess.run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'GPU\\[0\\]'",shell=True,capture_output=True,text=True)
    return pr.stdout.strip()[:250]

def needle_cell(emit, tag, ctx, depth, ctk, target_prompt_tokens):
    prompt, ptok = build_prompt(target_prompt_tokens, depth)
    # exact needle depth: tokens before needle / total
    prefix=prompt.split(NEEDLE)[0]
    depth_tok=round(ntok(prefix)/ptok*100,1) if ptok else None
    rc, gen, raw, secs = run_cli(prompt, ctx, ctk)
    passed = CODE in gen
    emit({'phase':'needle','tag':tag,'ctx':ctx,'depth_nominal_pct':int(depth*100),'depth_token_pct':depth_tok,
          'kv':ctk,'rc':rc,'prompt_tokens_llama':ptok,'gen':gen[:200],'pass':passed,'secs':secs,
          'raw_tail': raw[-300:] if (rc!=0 or not passed) else ''})
    return passed
OUT=os.path.join(HOME,"wave4-results-follow-needle"); os.makedirs(OUT,exist_ok=True)
jf=open(OUT+'/results_a.jsonl','w')
def emit(row):
    jf.write(json.dumps(row)+'\n'); jf.flush()
    print('[%s] %s'%(time.strftime('%H:%M:%S'),str(row)[:700]),flush=True)
emit({'phase':'vram_baseline','vram':vram(),'code':CODE})
ok=tok_start(); emit({'phase':'tok_server_up','ok':ok})
if not ok:
    jf.close(); print('NEEDLE_A DONE (tok server failed)',flush=True); _stop=True; raise SystemExit
tok_init()
emit({'phase':'tok_counts','sent_tok':SENT_TOK,'q_tok':Q_TOK,'needle_tok':NEEDLE_TOK})
PROMPTS={}
# prebuild all prompts while token server is up
ctl_prompt, ctl_ptok = build_prompt(500, 0.5)
PROMPTS['control']=ctl_prompt
cells=[]
for ctk in ('f16','q8_0','q4_0'):
    for depth in (0.10,0.50,0.90):
        p,pt = build_prompt(16384-256, depth)
        cells.append((f'c16384_{ctk}_d{int(depth*100)}',16384,depth,ctk,p,pt))
        emit({'phase':'prebuilt','tag':cells[-1][0],'prompt_tokens_llama':pt})
tok_stop()
emit({'phase':'vram_after_tok','vram':vram()})
# control via needle_cell-like inline (prompt prebuilt)
def run_cell(tag, ctx, depth, ctk, prompt, ptok):
    prefix=prompt.split(NEEDLE)[0]
    # depth token pct unavailable post-tok-stop; nominal only
    rc, gen, raw, secs = run_cli(prompt, ctx, ctk)
    passed = CODE in gen
    emit({'phase':'needle','tag':tag,'ctx':ctx,'depth_nominal_pct':int(depth*100),'kv':ctk,'rc':rc,
          'prompt_tokens_llama':ptok,'gen':gen[:200],'pass':passed,'secs':secs,
          'raw_tail': raw[-300:] if (rc!=0 or not passed) else ''})
    return passed
ctl=run_cell('control_500',2048,0.5,'f16',ctl_prompt,ctl_ptok)
if not ctl:
    emit({'phase':'CONTROL_FAILED_STOP'})
    jf.close(); print('NEEDLE_A DONE (control failed)',flush=True); _stop=True; raise SystemExit
for tag,ctx,depth,ctk,p,pt in cells:
    run_cell(tag,ctx,depth,ctk,p,pt)
emit({'phase':'vram_after','vram':vram()})
jf.close(); print('NEEDLE_A DONE',flush=True); _stop=True
