import subprocess, threading, time, os, sys, json

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

# print the cmpr rel_l2 details from the g1b partial file
for l in open('~/wave4-results-g1b/results.jsonl'):
    r = json.loads(l)
    if r.get('mode') in ('cmpr', 'cmprA', 'cmprB'):
        print({k: r.get(k) for k in ('mode', 'dtype', 'layout', 'M', 'N', 'K', 'idx', 'idx_a', 'idx_b',
              'bit_identical', 'n_diff', 'n_elem', 'max_abs_diff', 'rel_l2')}, flush=True)

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "wave4", "g1")
OUT = os.path.join(HOME, "wave4-results-g1c"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print(row, flush=True)

e = dict(os.environ)
e['LD_LIBRARY_PATH'] = '/opt/rocm/lib:' + e.get('LD_LIBRARY_PATH', '')
e['HIPBLASLT_TENSILE_LIBPATH'] = '/opt/rocm/lib/hipblaslt/library/gfx1201'
e['TENSILE_AUTO_GSU_ALGO'] = '1'
p = subprocess.Popen([WORK + '/wave4_bench'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, text=True, env=e, bufsize=1)
def ask(line):
    p.stdin.write(line + '\n'); p.stdin.flush()
    while True:
        r = p.stdout.readline()
        if not r: raise RuntimeError('bench died on ' + line)
        r = r.strip()
        if '{' in r:
            try: return json.loads(r[r.index('{'):r.rindex('}') + 1])
            except Exception: pass

for B in (17, 64, 256, 4096):
    r = ask(f"bp bf16 NN 128 128 4096 {B}"); r.update(phase='p48bp'); emit(r)
DET = [('bf16','NT',128,128,16384), ('fp16','NT',128,128,65536), ('bf16','NN',2048,4096,4096),
       ('fp32','NT',128,128,65536), ('fp16','TN',16,2,1048576)]
for (dt, lay, M, N, K) in DET:
    r = ask(f"36 {dt} {lay} {M} {N} {K} 200"); r.update(phase='p3rep'); emit(r)
for (dt, lay, M, N, K) in DET[:3]:
    r = ask(f"36c {dt} {lay} {M} {N} {K} 30"); r.update(phase='p3conc'); emit(r)
p.stdin.close(); jf.close()
print('G1C DONE', flush=True)
_stop = True
