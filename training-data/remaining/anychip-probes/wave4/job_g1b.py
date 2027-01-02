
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
cpp = zlib.decompress(base64.b64decode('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')).decode()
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
