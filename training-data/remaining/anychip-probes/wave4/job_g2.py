import subprocess, threading, time, os, sys, json, ctypes

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "wave4-results-g2"); os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(HOME, "wave4", "g2"); os.makedirs(WORK, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), row), flush=True)

def sh(cmd, t=120):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t).stdout.strip()
    except Exception as e:
        return f"ERR {e}"

env = {'date': sh('date -Is'), 'rocm_version': sh('cat /opt/rocm/.info/version'),
       'rocminfo_agents': sh("/opt/rocm/bin/rocminfo | grep -E 'Name:|Marketing Name:' | head -20"),
       'lspci': sh("lspci -d 1002: | head -10")}
emit({'phase': 'env', **env})

fix = sh("for d in /sys/bus/pci/devices/*/; do v=$(cat $d/vendor 2>/dev/null); "
         "if [ \"$v\" = \"0x1002\" ]; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; fi; done; "
         "for d in /sys/bus/pci/devices/*/; do v=$(cat $d/vendor 2>/dev/null); "
         "if [ \"$v\" = \"0x1002\" ]; then echo \"$d vendor=$v class=$(cat $d/class 2>/dev/null) power/control=$(cat $d/power/control 2>/dev/null)\"; fi; done")
emit({'phase': 'fixset', 'record': fix})

# ---- #14 allocation ceiling via ctypes hipMalloc (any python) ----
hip = ctypes.CDLL('/opt/rocm/lib/libamdhip64.so')
cnt = ctypes.c_int()
hip.hipGetDeviceCount(ctypes.byref(cnt))
for i in range(cnt.value):
    hip.hipSetDevice(i)
    namebuf = ctypes.create_string_buffer(256)
    hip.hipDeviceGetName(namebuf, 256, i)
    name = namebuf.value.decode()
    props = ctypes.create_string_buffer(4096)
    total = 0
    if hip.hipGetDeviceProperties(props, i) == 0:
        total = ctypes.cast(props, ctypes.POINTER(ctypes.c_size_t))[24]  # not relied on; torch reports totals
    def try_alloc(gib):
        ptr = ctypes.c_void_p()
        rc = hip.hipMalloc(ctypes.byref(ptr), int(gib * 2**30))
        if rc == 0:
            hip.hipFree(ptr); return True
        hip.hipGetLastError()
        return False
    best = 0.0; g = 1.0
    while g <= 40 and try_alloc(g):
        best = g; g *= 2
    lo_b, hi_b = best, min(g, 40.0)
    while hi_b - lo_b > 0.25:
        mid = (lo_b + hi_b) / 2
        if try_alloc(mid): lo_b = mid
        else: hi_b = mid
    emit({'phase': 'p14', 'device': i, 'name': name, 'largest_single_alloc_gib': round(lo_b, 2)})

# ---- torch part, run under the torch venv python ----
TORCH_PART = r'''
import torch, time, json, sys
def emit(row): print("ROWJSON " + json.dumps(row), flush=True)
assert torch.cuda.is_available()
n = torch.cuda.device_count()
devs = {}
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    devs[i] = {'name': p.name, 'total_gb': p.total_memory / 2**30, 'cu': p.multi_processor_count}
    emit({'phase': 'device', 'index': i, **devs[i]})
def bench(fn, warmup=5, rounds=15):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort(); return ts[len(ts) // 2]
THEO_BW = {'9070': 640.0, '5700': 448.0, 'Graphics': 89.6}
def theo(name):
    for k, v in THEO_BW.items():
        if k in name: return v
for i in range(n):
    name = devs[i]['name']
    torch.cuda.set_device(i)
    SZ = 256 * 1024 * 1024
    try:
        a = torch.empty(SZ, dtype=torch.float32, device=i)
        b = torch.empty(SZ, dtype=torch.float32, device=i)
        a.fill_(1.0); b.fill_(2.0)
        bytes_rw = SZ * 4
        res = {}
        t = bench(lambda: b.copy_(a)); res['copy_gbs'] = 2 * bytes_rw / (t / 1e3) / 1e9
        t = bench(lambda: a.fill_(3.0)); res['write_gbs'] = bytes_rw / (t / 1e3) / 1e9
        t = bench(lambda: a.sum()); res['readsum_gbs'] = bytes_rw / (t / 1e3) / 1e9
        idx = torch.randint(0, SZ, (SZ // 16,), device=i)
        t = bench(lambda: a[idx]); res['gather_gbs'] = (SZ // 16) * 4 / (t / 1e3) / 1e9
        src = a.view(-1, 8)[:, 0]
        dst = torch.empty_like(src)
        t = bench(lambda: dst.copy_(src))
        res['strided8_gbs_effective'] = 2 * dst.numel() * 4 / (t / 1e3) / 1e9
        res['strided8_gbs_touched'] = 2 * (SZ * 4) / (t / 1e3) / 1e9
        th = theo(name)
        emit({'phase': 'p28', 'device': i, 'name': name, 'theoretical_gbs': th,
              **{k: round(v, 1) for k, v in res.items()},
              'copy_pct_of_theo': round(res['copy_gbs'] / th * 100, 1) if th else None})
        del a, b, idx, src, dst
        torch.cuda.empty_cache()
    except Exception as e:
        emit({'phase': 'p28', 'device': i, 'name': name, 'error': str(e)[:200]})
# launch overhead on the 9070 (find by name)
i9070 = next(i for i in range(n) if '9070' in devs[i]['name'])
torch.cuda.set_device(i9070)
x = torch.zeros(1, device=i9070)
a16 = torch.zeros(16, 3, device=i9070); b16 = torch.zeros(3, 1, device=i9070)
for label, fn in (('add_1elem', lambda: x.add_(1.0)), ('mm_1x1', lambda: torch.mm(a16[:1, :1], b16[:1, :1])),
                  ('mm_16x1x3', lambda: torch.mm(a16, b16))):
    for N in (100, 10000):
        for _ in range(50): fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N): fn()
        enqueue_us = (time.perf_counter() - t0) / N * 1e6
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N):
            fn(); torch.cuda.synchronize()
        sync_us = (time.perf_counter() - t0) / N * 1e6
        emit({'phase': 'p20', 'op': label, 'n': N, 'enqueue_us_per_launch': round(enqueue_us, 2),
              'sync_us_per_launch': round(sync_us, 2)})
print("TORCH_PART_DONE", flush=True)
'''
tp = os.path.join(WORK, 'torch_part.py')
open(tp, 'w').write(TORCH_PART)
pr = subprocess.Popen([os.path.expanduser('~/torch211-venv/bin/python'), tp],
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in pr.stdout:
    line = line.rstrip()
    if line.startswith('ROWJSON '):
        emit(json.loads(line[8:]))
    else:
        print('[torch] ' + line, flush=True)
pr.wait()
emit({'phase': 'torch_part_exit', 'rc': pr.returncode})

# ---- #10 warmth ----
def drop_caches():
    sh("sync; sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches'", 60)
def read_file(path, nbytes):
    t0 = time.perf_counter(); got = 0
    with open(path, 'rb') as f:
        while got < nbytes:
            chunk = f.read(1 << 22)
            if not chunk: break
            got += len(chunk)
    return time.perf_counter() - t0, got
GGUF = '/mnt/nvme-stage/our-exl3/doors/glimmer/glimmer-master-f16.gguf'
drop_caches(); t_cold, got = read_file(GGUF, 2 << 30)
t_warm, _ = read_file(GGUF, 2 << 30)
emit({'phase': 'p10', 'test': 'gguf_read_2GiB', 'cold_s': round(t_cold, 2), 'warm_s': round(t_warm, 2),
      'cold_GBs': round(got / t_cold / 1e9, 2), 'warm_GBs': round(got / t_warm / 1e9, 2)})
BENCH = os.path.expanduser('~/wave4/g1/wave4_bench')
def bench_first():
    e = dict(os.environ); e['TENSILE_AUTO_GSU_ALGO'] = '1'
    t0 = time.perf_counter()
    subprocess.run([BENCH], input='34 bf16 NN 512 512 512 8 10\n', capture_output=True, text=True, env=e, timeout=300)
    return time.perf_counter() - t0
drop_caches(); c1 = bench_first(); w1 = bench_first()
emit({'phase': 'p10', 'test': 'bench_process_first_gemm', 'cold_s': round(c1, 2), 'warm_s': round(w1, 2)})

jf.close()
print('G2 DONE', flush=True)
_stop = True
