# shared needle logic included via exec in part jobs
import subprocess, threading, time, os, json, re

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
BIN = os.path.expanduser('~/wave4-llama/build/bin')
MODEL = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
CODE = 'ZEPHYR-4815'
NEEDLE = f"The special passcode for the archive is {CODE}."
QUESTION = "\n\nQuestion: What is the special passcode for the archive? Answer with the code only.\nAnswer:"
SENTENCES = [
    "The river flows quietly through the valley in the early morning light.",
    "A small garden behind the library is tended by volunteers every spring.",
    "The train arrives at the station shortly after sunrise each weekday.",
    "She kept a notebook of recipes gathered from neighbours and friends.",
    "The old lighthouse has guided ships along this coast for a century.",
    "Farmers bring their produce to the market square on Saturday mornings.",
    "The workshop repairs bicycles, clocks, and other household machines.",
    "Children walk to school along the path beside the stone wall.",
]
ENV = dict(os.environ, ROCR_VISIBLE_DEVICES='0')

def run_cli(prompt, ctx, ctk, ctv, n=32, t=1200):
    cmd = [BIN + '/llama-cli', '-m', MODEL, '-p', prompt, '-n', str(n),
           '-c', str(ctx), '-ngl', '99', '-fa', '1',
           '--cache-type-k', ctk, '--cache-type-v', ctv,
           '--temp', '0', '--seed', '42', '--no-display-prompt']
    t0 = time.time()
    try:
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=t, env=ENV)
        return pr.returncode, pr.stdout, pr.stderr, round(time.time()-t0,1)
    except subprocess.TimeoutExpired as e:
        return -99, (e.stdout or b'').decode() if isinstance(e.stdout, bytes) else (e.stdout or ''), 'TIMEOUT', round(time.time()-t0,1)

def prompt_tokens_from_stderr(err):
    # llama.cpp timings: "prompt eval time = ... ms /  NNN tokens"
    m = re.findall(r'prompt eval time\s*=.*?/\s*(\d+)\s*tokens', err)
    if m: return int(m[-1])
    m = re.findall(r'n_p_eval\s*=\s*(\d+)', err)
    return int(m[-1]) if m else None

def vram():
    pr = subprocess.run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'GPU\\[0\\]' ", shell=True, capture_output=True, text=True)
    return pr.stdout.strip()[:200]
OUT = os.path.join(HOME, "wave4-results-follow-needle"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results_a.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:700]), flush=True)

emit({'phase':'vram_baseline','vram':vram(),'code':CODE})

# calibration: 200 filler sentences, no needle
cal_prompt = ' '.join(SENTENCES[i % len(SENTENCES)] for i in range(200)) + QUESTION
rc, out, err, secs = run_cli(cal_prompt, 4096, 'f16', 'f16', n=8)
ptok = prompt_tokens_from_stderr(err)
emit({'phase':'calib','rc':rc,'prompt_tokens_for_200_sent_plus_q':ptok,'gen':out[:120],'secs':secs,'err_tail':err[-300:]})
# tokens per sentence: subtract question tokens estimate via a question-only run
rc2, out2, err2, secs2 = run_cli('Hello.' + QUESTION, 1024, 'f16', 'f16', n=8)
qtok = prompt_tokens_from_stderr(err2)
emit({'phase':'calib_q','rc':rc2,'prompt_tokens_hello_plus_q':qtok,'gen':out2[:120]})
# assume 'Hello.' ~2 tokens; sentence tokens:
if ptok and qtok:
    TOK_PER_SENT = (ptok - (qtok - 2)) / 200.0
else:
    TOK_PER_SENT = 13.0
emit({'phase':'tok_per_sentence','value':TOK_PER_SENT})

def build_prompt(target_tokens, depth_frac):
    total_sent = max(10, int(round(target_tokens / TOK_PER_SENT)))
    idx = int(total_sent * depth_frac)
    parts = []
    for i in range(total_sent):
        if i == idx: parts.append(NEEDLE)
        parts.append(SENTENCES[i % len(SENTENCES)])
    return ' '.join(parts) + QUESTION

def needle_cell(tag, ctx, depth, ctk, target_prompt_tokens):
    prompt = build_prompt(target_prompt_tokens, depth)
    rc, out, err, secs = run_cli(prompt, ctx, ctk, ctk, n=32)
    ptok = prompt_tokens_from_stderr(err)
    gen = out.strip()
    passed = CODE in gen
    emit({'phase':'needle','tag':tag,'ctx':ctx,'depth_pct':int(depth*100),'kv':ctk,
          'rc':rc,'prompt_tokens':ptok,'gen':gen[:200],'pass':passed,'secs':secs,
          'err_tail': err[-250:] if rc!=0 else ''})
    return passed

# control: ~500-token prompt, f16, needle at 50%
ctl = needle_cell('control_500', 2048, 0.5, 'f16', 500)
if not ctl:
    emit({'phase':'CONTROL_FAILED_STOP'})
    jf.close(); print('NEEDLE_A DONE (control failed)', flush=True); _stop=True
    raise SystemExit
# 16k cells: prompt target = 16384-256
for ctk in ('f16','q8_0','q4_0'):
    for depth in (0.10,0.50,0.90):
        needle_cell(f'c16384_{ctk}_d{int(depth*100)}', 16384, depth, ctk, 16384-256)
emit({'phase':'vram_after','vram':vram()})
jf.close()
print('NEEDLE_A DONE', flush=True)
_stop=True
