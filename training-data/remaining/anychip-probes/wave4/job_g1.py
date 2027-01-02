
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

cpp = zlib.decompress(base64.b64decode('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')).decode()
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
