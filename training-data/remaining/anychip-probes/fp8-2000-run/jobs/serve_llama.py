#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: llama-server serving legs (production stack dynamics).
llama.cpp has no FP8 weight type in this build; the quantised-serving arm
here is the 8-bit KV cache (q8_0) vs f16 KV, and FP8 deltas proper come from
the torch engine (serve_torch1/2). Legs: load time vs file size, first-
request effects, restart determinism, seeded repeatability (DETERM 1825
1852 1853 1854), concurrency scaling, long-generation divergence between
KV arms (1824 real-model form), special-token prompts.
Per-leg checkpointing to serve_llama.json."""
import subprocess, time, json, urllib.request
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
BIN = os.path.expanduser('~/wave4-llama/build/bin')
SRV = f'{BIN}/llama-server'
GLIM = os.path.expanduser('~/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf')
if not os.path.exists(GLIM):
    GLIM = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
QWEN = '/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
OUTP = os.path.expanduser('~/fp8-2000-run-out/serve_llama.json')
CK = {}
if os.path.exists(OUTP): CK = json.load(open(OUTP))
def save():
    with open(OUTP, 'w') as f: json.dump(CK, f, indent=1, default=str)
ENV = dict(os.environ); ENV['HIP_VISIBLE_DEVICES'] = '0'; ENV['ROCR_VISIBLE_DEVICES'] = '0'; ENV['TENSILE_AUTO_GSU_ALGO'] = '1'
PORT = 18099
def start_server(model, ngl, ctk='f16', ctv='f16', np_=4, extra=()):
    cmd = [SRV, '-m', model, '-ngl', str(ngl), '--port', str(PORT), '-np', str(np_),
           '--cache-type-k', ctk, '--cache-type-v', ctv, '-c', '8192'] + list(extra)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV, bufsize=1)
    s = time.time()
    while time.time() - s < 600:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=5) as r:
                if r.status == 200:
                    return p, time.time()-s
        except Exception:
            pass
        if p.poll() is not None:
            return p, -1
        time.sleep(3)
    return p, -2
def stop_server(p):
    try:
        p.terminate(); p.wait(timeout=30)
    except Exception:
        try: p.kill()
        except Exception: pass
    time.sleep(3)
def completion(prompt, n=128, temp=0.0, seed=None, cache_prompt=False):
    body = {'prompt': prompt, 'n_predict': n, 'temperature': temp, 'cache_prompt': cache_prompt}
    if seed is not None: body['seed'] = seed
    if temp == 0.0: body['top_k'] = 1
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion',
                                 data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    s = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    d['_wall'] = time.time()-s
    return d
PROMPT = ("The harbour town of Millbrook kept its records in a blue ledger. "
          "In the spring of 1911 the council voted to rebuild the pier, and the clerk "
          "recorded every plank, nail, and wage in a careful hand. ") * 6
# ---- leg 1: f16 KV server: load, first-request, repeats, restart, concurrency
if 'glim_f16' not in CK:
    res = {}
    p, lt = start_server(GLIM, 30)
    res['load_s'] = round(lt, 1); res['size_GB'] = round(os.path.getsize(GLIM)/1e9, 2)
    hb(f'glimmer f16 server up in {lt:.0f}s')
    if lt > 0:
        d1 = completion(PROMPT, 128)
        res['first_tokens'] = d1.get('tokens_predicted'); res['first_ttft_ms'] = round(d1['timings']['prompt_ms'], 1)
        res['first_dec_tps'] = round(d1['timings']['predicted_per_second'], 2)
        txt1 = d1['content']
        d2 = completion(PROMPT, 128)
        res['second_ttft_ms'] = round(d2['timings']['prompt_ms'], 1)
        res['repeat_identical'] = (d2['content'] == txt1)
        reps = [completion(PROMPT, 64)['content'] for _ in range(3)]
        res['greedy_repeat_match'] = all(r == reps[0] for r in reps)
        seeded = [completion(PROMPT, 64, temp=0.8, seed=42)['content'] for _ in range(2)]
        res['seeded_sample_match'] = (seeded[0] == seeded[1])
        d384 = completion(PROMPT, 384)
        CK['glim_f16_txt'] = d384['content']
        res['f16_dec_tps_384'] = round(d384['timings']['predicted_per_second'], 2)
        # concurrency: 4 parallel
        import threading
        outs = []
        def work():
            outs.append(completion(PROMPT, 96)['timings']['predicted_per_second'])
        ths = [threading.Thread(target=work) for _ in range(4)]
        s = time.time()
        for th in ths: th.start()
        for th in ths: th.join()
        res['conc4_agg_tps'] = round(4*96/(time.time()-s), 2)
        res['conc4_each_tps'] = [round(x, 1) for x in outs]
        hb(f"conc4 agg {res['conc4_agg_tps']} tps")
        res['txt_sample'] = txt1[:200]
        CK['glim_f16'] = res; save()
        stop_server(p)
        # restart determinism
        p, lt2 = start_server(GLIM, 30)
        if lt2 > 0:
            d3 = completion(PROMPT, 128)
            CK['glim_f16']['restart_identical'] = (d3['content'] == txt1)
            CK['glim_f16']['load2_s'] = round(lt2, 1)
            save()
        stop_server(p)
    else:
        CK['glim_f16'] = res; save(); stop_server(p)
# ---- leg 2: q8_0 KV server: divergence vs f16 arm
if 'glim_q8kv' not in CK and 'glim_f16' in CK:
    res = {}
    p, lt = start_server(GLIM, 30, ctk='q8_0', ctv='q8_0')
    res['load_s'] = round(lt, 1)
    if lt > 0:
        d = completion(PROMPT, 384)
        res['dec_tps'] = round(d['timings']['predicted_per_second'], 2)
        res['ttft_ms'] = round(d['timings']['prompt_ms'], 1)
        CK['glim_q8kv_txt'] = d['content']
        res['gen_chars'] = len(d['content'])
        hb(f"q8kv gen done {res['dec_tps']} tps")
    CK['glim_q8kv'] = res; save(); stop_server(p)
# ---- leg 3: Qwen4 load point + MoE serving speed
if 'qwen_load' not in CK:
    res = {}
    p, lt = start_server(QWEN, 18)
    res['load_s'] = round(lt, 1)
    import glob
    res['size_GB'] = round(sum(os.path.getsize(x) for x in glob.glob('/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/*.gguf'))/1e9, 2)
    if lt > 0:
        d = completion(PROMPT, 128)
        res['dec_tps'] = round(d['timings']['predicted_per_second'], 2)
        res['ttft_ms'] = round(d['timings']['prompt_ms'], 1)
        hb(f"qwen4 dec {res['dec_tps']} tps ttft {res['ttft_ms']} ms")
    CK['qwen_load'] = res; save(); stop_server(p)
print('RESULT ' + json.dumps({k: (list(v)[:8] if isinstance(v, dict) else str(v)[:60]) for k, v in CK.items() if not k.endswith('_txt')}, default=str)[:1200], flush=True)
hb('DONE')
