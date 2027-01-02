
import subprocess, threading, time, os, sys, json, zlib, base64

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "wave4", "g1"); os.makedirs(WORK, exist_ok=True)
OUT = os.path.join(HOME, "wave4-results-g1b"); os.makedirs(OUT, exist_ok=True)
cpp = zlib.decompress(base64.b64decode('TRAINING_PAYLOAD payloads/f78c7059daee546f.b64.txt')).decode()
open(os.path.join(WORK, "wave4_bench.cpp"), "w").write(cpp)

def sh(cmd):
    print("+", cmd, flush=True)
    pr = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in pr.stdout: print(line, end="", flush=True)
    pr.wait(); print(f"[exit {pr.returncode}]", flush=True)
    return pr.returncode

rc = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o %s/wave4_bench %s/wave4_bench.cpp -lhipblaslt -lamdhip64" % (WORK, WORK))
assert rc == 0, "compile failed"

class Bench:
    def __init__(self, prefix="/opt/rocm"):
        e = dict(os.environ)
        e['LD_LIBRARY_PATH'] = prefix + '/lib:' + e.get('LD_LIBRARY_PATH', '/opt/rocm/lib')
        e['HIPBLASLT_TENSILE_LIBPATH'] = prefix + '/lib/hipblaslt/library/gfx1201'
        e['TENSILE_AUTO_GSU_ALGO'] = '1'
        e.pop('TENSILE_DB', None)
        self.p = subprocess.Popen([WORK + '/wave4_bench'], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=e, bufsize=1)
    def _read(self):
        while True:
            r = self.p.stdout.readline()
            if not r: raise RuntimeError('bench died')
            r = r.strip()
            if '{' in r:
                try: return json.loads(r[r.index('{'):r.rindex('}') + 1])
                except Exception: pass
    def ask(self, line, nlines=1):
        self.p.stdin.write(line + '\n'); self.p.stdin.flush()
        return [self._read() for _ in range(nlines)]
    def close(self):
        try: self.p.stdin.close()
        except Exception: pass

jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s %s %s %sx%sx%s %s' % (time.strftime('%H:%M:%S'), row.get('phase'), row.get('mode'),
          row.get('dtype'), row.get('M'), row.get('N'), row.get('K'),
          {k: row[k] for k in ('bit_identical', 'n_diff', 'distinct_patterns', 'index', 'rel_l2', 'error') if k in row}), flush=True)

b = Bench()
# --- remedial cmp for the 7 missing flip shapes ---
MISSING = [('fp32','TN',1,1,16384), ('fp32','TN',2,2,16384), ('fp32','TN',16,16,16384),
           ('fp32','TN',32,32,16384), ('fp32','TN',100,100,16384), ('fp32','TN',128,128,16384),
           ('fp32','TN',1,4096,16384)]
for (dt, lay, M, N, K) in MISSING:
    r = b.ask(f"37 {dt} {lay} {M} {N} {K}")[0]; r.update(phase='p48w'); emit(r)
    picks = {p['workspace']: p['index'] for p in r.get('picks', [])}
    uniq = sorted(set(picks.values()))
    if len(uniq) == 2:
        for row in b.ask(f"cmp {dt} {lay} {M} {N} {K} {uniq[0]} {uniq[1]}", nlines=3):
            row.update(phase='p48cmp'); emit(row)
    else:
        emit({'phase': 'p48cmp', 'mode': 'note', 'dtype': dt, 'layout': lay, 'M': M, 'N': N, 'K': K,
              'unique_picks': uniq})
# --- cmpr: random-input cross-pick bit checks ---
CMPR = [('fp32','TN',64,64,16384,14070,14109), ('bf16','NN',4,4,65536,4376,4381),
        ('fp16','TN',16,2,1048576,9983,10612), ('bf16','NN',2048,4096,4096,4383,4326)]
for (dt, lay, M, N, K, ia, ib) in CMPR:
    for row in b.ask(f"cmpr {dt} {lay} {M} {N} {K} {ia} {ib}", nlines=3):
        row.update(phase='p48cmpr'); emit(row)
# --- bp remainder ---
for B in (17, 64, 256, 4096):
    r = b.ask(f"bp bf16 NN 128 128 4096 {B}")[0]; r.update(phase='p48bp'); emit(r)
# --- determinism rerun (fresh pipe, single-line modes) ---
DET = [('bf16','NT',128,128,16384), ('fp16','NT',128,128,65536), ('bf16','NN',2048,4096,4096),
       ('fp32','NT',128,128,65536), ('fp16','TN',16,2,1048576)]
for (dt, lay, M, N, K) in DET:
    r = b.ask(f"36 {dt} {lay} {M} {N} {K} 200")[0]; r.update(phase='p3rep'); emit(r)
for (dt, lay, M, N, K) in DET[:3]:
    r = b.ask(f"36c {dt} {lay} {M} {N} {K} 30")[0]; r.update(phase='p3conc'); emit(r)
b.close(); jf.close()
print('G1B DONE', flush=True)
_stop = True
