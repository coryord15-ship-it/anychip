import os, sys
try:
    import transformers  # noqa
except ImportError:
    _vp = os.path.expanduser('~/torch211-venv/bin/python')
    if os.path.abspath(sys.executable) != os.path.abspath(_vp):
        os.execv(_vp, [_vp, os.path.abspath(__file__)])
import subprocess, threading, time, os, json, re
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
# tokenizer (model's own HF tokenizer)
from transformers import AutoTokenizer
TOK=AutoTokenizer.from_pretrained('/mnt/nvme-stage/models/glimmer-1.5-hf')
def ntok(s): return len(TOK(s, add_special_tokens=False)['input_ids'])
SENT_TOK=[ntok(s+' ') for s in SENTENCES]
Q_TOK=ntok(QUESTION)
NEEDLE_TOK=ntok(NEEDLE+' ')

def build_prompt(target_tokens, depth_frac):
    # filler tokens budget excludes needle+question
    budget=target_tokens-NEEDLE_TOK-Q_TOK
    parts=[]; used=0; i=0
    needle_at=int(budget*depth_frac)
    inserted=False
    while used<budget:
        if not inserted and used>=needle_at:
            parts.append(NEEDLE); inserted=True
        s=SENTENCES[i%len(SENTENCES)]; parts.append(s); used+=SENT_TOK[i%len(SENTENCES)]; i+=1
    if not inserted: parts.append(NEEDLE)
    return ' '.join(parts)+QUESTION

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
    prompt=build_prompt(target_prompt_tokens, depth)
    ptok=ntok(prompt)
    rc, gen, raw, secs = run_cli(prompt, ctx, ctk)
    passed = CODE in gen
    emit({'phase':'needle','tag':tag,'ctx':ctx,'depth_pct':int(depth*100),'kv':ctk,'rc':rc,
          'prompt_tokens_hf':ptok,'gen':gen[:200],'pass':passed,'secs':secs,
          'raw_tail': raw[-300:] if (rc!=0 or not passed) else ''})
    return passed
OUT=os.path.join(HOME,"wave4-results-follow-needle"); os.makedirs(OUT,exist_ok=True)
jf=open(OUT+'/results_a.jsonl','w')
def emit(row):
    jf.write(json.dumps(row)+'\n'); jf.flush()
    print('[%s] %s'%(time.strftime('%H:%M:%S'),str(row)[:700]),flush=True)
emit({'phase':'vram_baseline','vram':vram(),'code':CODE,'sent_tok':SENT_TOK,'q_tok':Q_TOK,'needle_tok':NEEDLE_TOK})
ctl=needle_cell(emit,'control_500',2048,0.5,'f16',500)
if not ctl:
    emit({'phase':'CONTROL_FAILED_STOP'})
    jf.close(); print('NEEDLE_A DONE (control failed)',flush=True); _stop=True; raise SystemExit
for ctk in ('f16','q8_0','q4_0'):
    for depth in (0.10,0.50,0.90):
        needle_cell(emit,f'c16384_{ctk}_d{int(depth*100)}',16384,depth,ctk,16384-256)
emit({'phase':'vram_after','vram':vram()})
jf.close(); print('NEEDLE_A DONE',flush=True); _stop=True
