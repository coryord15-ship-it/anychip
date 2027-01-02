
import subprocess, threading, time, os, sys, json, zlib, base64

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "wave4", "g1"); os.makedirs(WORK, exist_ok=True)
OUT = os.path.join(HOME, "wave4-results-g1"); os.makedirs(OUT, exist_ok=True)
VAL = os.path.join(HOME, "rocm-pr16616-nt-validation-20261230")

cpp = zlib.decompress(base64.b64decode('TRAINING_PAYLOAD payloads/d6d7bedd6318fda3.b64.txt')).decode()
open(os.path.join(WORK, "wave4_bench.cpp"), "w").write(cpp)

def sh(cmd, cwd=None):
    print("+", cmd, flush=True)
    pr = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in pr.stdout: print(line, end="", flush=True)
    pr.wait(); print(f"[exit {pr.returncode}]", flush=True)
    return pr.returncode

rc = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o %s/wave4_bench %s/wave4_bench.cpp -lhipblaslt -lamdhip64" % (WORK, WORK))
assert rc == 0, "compile failed"

STACKS = {"system": "/opt/rocm",
          "base2": os.path.join(VAL, "install-base2"),
          "pr2": os.path.join(VAL, "install-pr2")}

def env_capture():
    cmds = {'date': 'date -Is', 'uname': 'uname -a',
            'rocminfo': '/opt/rocm/bin/rocminfo | head -40',
            'rocm_version': 'cat /opt/rocm/.info/version 2>/dev/null',
            'hipcc': '/opt/rocm/bin/hipcc --version',
            'git_llama': 'cd ~/wave4-llama/src && git rev-parse HEAD'}
    with open(OUT + '/environment.txt', 'w') as f:
        for k, c in cmds.items():
            f.write(f"\n=== {k}: {c}\n")
            f.write(subprocess.run(c, shell=True, capture_output=True, text=True).stdout)
env_capture()

class Bench:
    def __init__(self, prefix):
        e = dict(os.environ)
        e['LD_LIBRARY_PATH'] = prefix + '/lib:' + e.get('LD_LIBRARY_PATH', '/opt/rocm/lib')
        e['HIPBLASLT_TENSILE_LIBPATH'] = prefix + '/lib/hipblaslt/library/gfx1201'
        e['TENSILE_AUTO_GSU_ALGO'] = '1'
        e.pop('TENSILE_DB', None)
        self.p = subprocess.Popen([WORK + '/wave4_bench'], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=e, bufsize=1)
    def ask(self, line):
        self.p.stdin.write(line + '\n'); self.p.stdin.flush()
        while True:
            r = self.p.stdout.readline()
            if not r: raise RuntimeError('bench died on: ' + line)
            r = r.strip()
            if '{' in r:
                try: return json.loads(r[r.index('{'):r.rindex('}') + 1])
                except Exception: pass
    def close(self):
        try: self.p.stdin.close()
        except Exception: pass

jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    keys = ('ratio', 'flip', 'bit_identical', 'n_diff', 'distinct_patterns', 'pick_index', 'out_hash', 'error')
    print('[%s] %s %s %s %sx%sx%s' % (time.strftime('%H:%M:%S'), row.get('phase'), row.get('mode'),
          row.get('dtype'), row.get('M'), row.get('N'), row.get('K')),
          {k: row[k] for k in keys if k in row}, flush=True)

t0 = time.time()
stock = Bench(STACKS['system'])

# ---------- #17 tile-boundary cliffs (mode 34 sweeps) ----------
CLIFF = []
for M in (60, 63, 64, 65, 68, 124, 127, 128, 129, 132, 252, 255, 256, 257, 260):
    CLIFF.append(('bf16', 'NN', M, 128, 4096)); CLIFF.append(('fp16', 'NN', M, 128, 4096))
for K in (4088, 4095, 4096, 4097, 4104, 8184, 8192, 8200, 16376, 16384, 16392):
    CLIFF.append(('bf16', 'NT', 128, 128, K))
for N in (63, 64, 65, 127, 128, 129, 255, 256, 257):
    CLIFF.append(('bf16', 'TN', 128, N, 4096))
for (dt, lay, M, N, K) in CLIFF:
    r = stock.ask(f"34 {dt} {lay} {M} {N} {K} 8 10"); r.update(phase='p17'); emit(r)

# ---------- #18 orientation grade (mode 34 x layouts) + padded LD (34p) ----------
for (M, N, K) in ((512, 512, 512), (1024, 256, 4096), (256, 1024, 1024), (2048, 512, 2048)):
    for dt in ('bf16', 'fp16'):
        for lay in ('NN', 'NT', 'TN', 'TT'):
            r = stock.ask(f"34 {dt} {lay} {M} {N} {K} 8 10"); r.update(phase='p18'); emit(r)
for (dt, lay, M, N, K) in (('bf16', 'NN', 512, 512, 512), ('bf16', 'TN', 512, 512, 512),
                           ('fp16', 'NN', 1024, 256, 4096), ('bf16', 'NT', 256, 1024, 1024)):
    for pad in (0, 1, 8, 128):
        r = stock.ask(f"34p {dt} {lay} {M} {N} {K} {pad}"); r.update(phase='p18p'); emit(r)

# ---------- #46 neighbourhood picker (mode 34, cand=16) ----------
OFFENDERS = [('bf16','NT',2,2,4096), ('bf16','NN',4,4,16384), ('bf16','NN',4,4,65536),
             ('fp16','NN',4,4,65536), ('bf16','NN',64,64,65536), ('fp16','NN',64,64,65536),
             ('bf16','NN',100,100,65536), ('fp16','NN',100,100,65536), ('bf16','NN',128,128,65536),
             ('fp16','NN',128,128,65536), ('bf16','NN',1024,1024,16384)]
panel = json.load(open(os.path.join(VAL, 'pickwatch-panel.json')))
SAMPLE46 = [(s['dtype'], s['layout'], s['M'], s['N'], s['K']) for s in panel[::5]][:36]
for (dt, lay, M, N, K) in OFFENDERS + SAMPLE46:
    r = stock.ask(f"34 {dt} {lay} {M} {N} {K} 16 10"); r.update(phase='p46'); emit(r)

# ---------- #48 pick-change determinism: workspace flips (37 -> cmp) ----------
FLIPS = [('fp16','TN',16,2,1048576), ('fp32','TN',1,1,16384), ('fp32','TN',2,2,16384),
         ('fp32','TN',4,4,16384), ('fp32','TN',8,8,16384), ('fp32','TN',16,16,16384),
         ('fp32','TN',32,32,16384), ('fp32','TN',64,64,16384), ('fp32','TN',100,100,16384),
         ('fp32','TN',128,128,16384), ('fp32','TN',256,256,16384), ('fp32','TN',512,512,16384),
         ('fp32','TN',1,4096,16384)]
for (dt, lay, M, N, K) in FLIPS:
    r = stock.ask(f"37 {dt} {lay} {M} {N} {K}"); r.update(phase='p48w'); emit(r)
    picks = {p['workspace']: p['index'] for p in r.get('picks', [])}
    uniq = sorted(set(picks.values()))
    if len(uniq) == 2:
        c = stock.ask(f"cmp {dt} {lay} {M} {N} {K} {uniq[0]} {uniq[1]}")
        c.update(phase='p48cmp'); emit(c)
# batch leg: bcmp across the #38 flip points (fp32 NN 16x1x3)
for (B1, B2) in ((4095, 4096), (139775, 139776)):
    r = stock.ask(f"bcmp fp32 NN 16 1 3 {B1} {B2}"); r.update(phase='p48b'); emit(r)
# batch picks for the bf16 mid shape (record only)
for B in (1, 8, 16, 17, 64, 256, 4096):
    r = stock.ask(f"bp bf16 NN 128 128 4096 {B}"); r.update(phase='p48bp'); emit(r)

# ---------- #3 determinism grading ----------
DET = [('bf16','NT',128,128,16384), ('fp16','NT',128,128,65536), ('bf16','NN',2048,4096,4096),
       ('fp32','NT',128,128,65536), ('fp16','TN',16,2,1048576)]
for (dt, lay, M, N, K) in DET:
    r = stock.ask(f"36 {dt} {lay} {M} {N} {K} 200"); r.update(phase='p3rep'); emit(r)
for (dt, lay, M, N, K) in DET[:3]:
    r = stock.ask(f"36c {dt} {lay} {M} {N} {K} 30"); r.update(phase='p3conc'); emit(r)
stock.close()
# cross-process + cross-stack output hashes
H36 = [('bf16','NT',128,128,16384), ('fp16','NN',4,4,65536), ('bf16','NN',2048,4096,4096),
       ('fp32','TN',128,128,16384), ('bf16','NT',128,128,262144), ('fp16','TN',16,2,1048576)]
for stack_name, reps in (('system', 3), ('pr2', 1), ('base2', 1)):
    for rep in range(reps):
        b = Bench(STACKS[stack_name])
        for (dt, lay, M, N, K) in H36:
            r = b.ask(f"h36 {dt} {lay} {M} {N} {K}")
            r.update(phase='p3hash', stack=stack_name, process_rep=rep); emit(r)
        b.close()

# ---------- #27 picker-boundary sentinel: panel pick map on 3 stacks ----------
old = {}
for sname in ('system', 'base2', 'pr2'):
    import glob
    for f in glob.glob(os.path.join(VAL, f'pickwatch-results-{sname}-*/results.jsonl')):
        for line in open(f):
            try: row = json.loads(line)
            except Exception: continue
            if row.get('mode') == '37':
                old[(sname, row['dtype'], row['layout'], row['M'], row['N'], row['K'])] = \
                    tuple(p['index'] for p in row.get('picks', []))
for stack_name in ('system', 'base2', 'pr2'):
    b = Bench(STACKS[stack_name])
    for s in panel:
        r = b.ask(f"37 {s['dtype']} {s['layout']} {s['M']} {s['N']} {s['K']}")
        key = (stack_name, s['dtype'], s['layout'], s['M'], s['N'], s['K'])
        newp = tuple(p['index'] for p in r.get('picks', []))
        r.update(phase='p27', stack=stack_name, wave3_picks=old.get(key),
                 same_as_wave3=(old.get(key) == newp))
        emit(r)
    b.close()

# ---------- #2 (partial): peak GEMM pick TFLOPS, stock ----------
b = Bench(STACKS['system'])
for (dt, M, N, K) in (('bf16', 8192, 8192, 8192), ('fp16', 8192, 8192, 8192),
                      ('fp32', 4096, 4096, 4096), ('bf16', 4096, 4096, 4096)):
    r = b.ask(f"34 {dt} NN {M} {N} {K} 8 5"); r.update(phase='p2peak'); emit(r)
b.close()

jf.close()
print('G1 DONE rows in %s elapsed=%.1fs' % (OUT, time.time() - t0), flush=True)
_stop = True
