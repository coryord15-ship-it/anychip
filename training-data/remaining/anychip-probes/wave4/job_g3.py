
import subprocess, threading, time, os, sys, json, zlib, base64

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "wave4", "g1"); os.makedirs(WORK, exist_ok=True)
OUT = os.path.join(HOME, "wave4-results-g3"); os.makedirs(OUT, exist_ok=True)
cpp = zlib.decompress(base64.b64decode('TRAINING_PAYLOAD payloads/73d868b00b2a3d74.b64.txt')).decode()
open(os.path.join(WORK, "wave4_bench.cpp"), "w").write(cpp)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), row), flush=True)

def sh(cmd):
    print("+", cmd, flush=True)
    pr = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in pr.stdout: print(line, end="", flush=True)
    pr.wait(); print(f"[exit {pr.returncode}]", flush=True)
    return pr.returncode

rc = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o %s/wave4_bench %s/wave4_bench.cpp -lhipblaslt -lamdhip64" % (WORK, WORK))
assert rc == 0, "compile failed"

# ---------- #19 fused epilogue ----------
e = dict(os.environ); e['TENSILE_AUTO_GSU_ALGO'] = '1'
lines = []
for (dt, lay, M, N, K) in (('bf16','NN',512,512,512), ('bf16','NN',1024,1024,4096), ('bf16','NN',4096,4096,4096),
                           ('bf16','TN',1024,1024,4096), ('fp16','NN',1024,1024,4096)):
    for kind in (1, 2, 3):
        lines.append(f"epi {dt} {lay} {M} {N} {K} {kind}")
pr = subprocess.Popen([WORK + '/wave4_bench'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                      stderr=subprocess.DEVNULL, text=True, env=e, bufsize=1)
for line in lines:
    pr.stdin.write(line + '\n'); pr.stdin.flush()
    while True:
        r = pr.stdout.readline()
        if not r: raise RuntimeError('bench died on ' + line)
        r = r.strip()
        if '{' in r:
            try:
                row = json.loads(r[r.index('{'):r.rindex('}') + 1]); break
            except Exception: pass
    row.update(phase='p19'); emit(row)
pr.stdin.close()

# ---------- torch part: #4, #5, #8 ----------
TORCH_PART = r"""
import torch, time, json
def emit(row): print("ROWJSON " + json.dumps(row), flush=True)
torch.cuda.set_device(0)
dev = torch.cuda.get_device_properties(0).name
emit({'phase': 'device', 'name': dev})
def bench(fn, warmup=5, rounds=15):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort(); return ts[len(ts) // 2]
def rel_l2(x, ref):
    return ((x.double() - ref.double()).norm() / ref.double().norm()).item()
g = torch.Generator(device=0).manual_seed(20261231)

# ===== #4 activation-side grading =====
for (M, N, K) in ((1024, 4096, 4096), (1024, 4096, 16384), (32, 4096, 4096)):
    for dist in ('gauss', 'outlier'):
        A = torch.randn(M, K, device=0, dtype=torch.float32, generator=g)
        if dist == 'outlier':
            A[:, ::97] *= 20.0
        B = torch.randn(K, N, device=0, dtype=torch.float32, generator=g) * 0.1
        ref = A @ B
        Bb = B.to(torch.bfloat16)
        paths = {}
        paths['bf16'] = A.to(torch.bfloat16) @ Bb
        paths['fp16'] = A.to(torch.float16) @ B.to(torch.float16)
        for nm, dtq in (('fp8e4m3', torch.float8_e4m3fn), ('fp8e5m2', torch.float8_e5m2)):
            for scope in ('tensor', 'row', 'col'):
                if scope == 'tensor': s = A.abs().max() / 448.0; Aq = (A / s).to(dtq)
                elif scope == 'row': s = (A.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-8); Aq = (A / s).to(dtq)
                else: s = (A.abs().amax(dim=0, keepdim=True) / 448.0).clamp(min=1e-8); Aq = (A / s).to(dtq)
                Bq = (B / (B.abs().max() / 448.0)).to(dtq)
                out = torch._scaled_mm(Aq, Bq.t(), scale_a=(s if scope != 'col' else s.t().contiguous().squeeze()),
                                       scale_b=(B.abs().max() / 448.0), out_dtype=torch.float32) if False else None
                # simpler correct route: dequantize in fp32 (error-only path) + timed _scaled_mm for tensor scope
                deq = Aq.float() * (s if scope == 'tensor' else s)
                paths[f'{nm}_{scope}_erronly'] = deq @ B
                if scope == 'tensor':
                    try:
                        o = torch._scaled_mm(Aq, Bq.t().contiguous(), scale_a=s, scale_b=(B.abs().max() / 448.0),
                                             out_dtype=torch.float32)
                        paths[f'{nm}_tensor'] = o
                    except Exception as ex:
                        emit({'phase': 'p4', 'error': f'scaled_mm {nm}: ' + str(ex)[:120]})
        # int8 dynamic (per-row) via _int_mm: A int8 rows, B int8
        try:
            sa = (A.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
            Ai = (A / sa).round().clamp(-127, 127).to(torch.int8)
            sb = (B.abs().max() / 127.0)
            Bi = (B / sb).round().clamp(-127, 127).to(torch.int8)
            paths['int8_row_erronly'] = (Ai.float() * sa) @ B
            paths['int8_row'] = torch._int_mm(Ai, Bi.t().contiguous().t()).float() * 1.0  # placeholder replaced below
            paths['int8_row'] = (torch._int_mm(Ai, Bi) .float()) * (sa * sb)
        except Exception as ex:
            emit({'phase': 'p4', 'error': 'int_mm: ' + str(ex)[:160]})
        for nm, out in paths.items():
            if out is None: continue
            emit({'phase': 'p4', 'M': M, 'N': N, 'K': K, 'dist': dist, 'path': nm,
                  'rel_l2': round(rel_l2(out.float(), ref), 6)})
        # timing on the timed paths (tensor-scope fp8 + bf16 + int8)
        try:
            t = bench(lambda: A.to(torch.bfloat16) @ Bb); emit({'phase': 'p4t', 'M': M, 'N': N, 'K': K, 'dist': dist, 'path': 'bf16', 'ms': round(t, 4)})
        except Exception: pass
        try:
            s = A.abs().max() / 448.0; Aq = (A / s).to(torch.float8_e4m3fn)
            Bq = (B / (B.abs().max() / 448.0)).to(torch.float8_e4m3fn)
            sbv = (B.abs().max() / 448.0)
            t = bench(lambda: torch._scaled_mm(Aq, Bq.t().contiguous(), scale_a=s, scale_b=sbv, out_dtype=torch.bfloat16))
            emit({'phase': 'p4t', 'M': M, 'N': N, 'K': K, 'dist': dist, 'path': 'fp8e4m3_tensor', 'ms': round(t, 4)})
        except Exception as ex:
            emit({'phase': 'p4t', 'error': str(ex)[:120]})
        try:
            sa = (A.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
            Ai = (A / sa).round().clamp(-127, 127).to(torch.int8)
            sb = (B.abs().max() / 127.0); Bi = (B / sb).round().clamp(-127, 127).to(torch.int8)
            t = bench(lambda: torch._int_mm(Ai, Bi))
            emit({'phase': 'p4t', 'M': M, 'N': N, 'K': K, 'dist': dist, 'path': 'int8', 'ms': round(t, 4)})
        except Exception as ex:
            emit({'phase': 'p4t', 'error': 'int8 timing: ' + str(ex)[:120]})
        del A, B, ref, paths
        torch.cuda.empty_cache()

# ===== #5 block-sparse =====
def blocksparse_mm(A, B, block, keep_frac, gen):
    M, K = A.shape; K2, N = B.shape
    nb_k, nb_n = K // block, N // block
    mask = (torch.rand(nb_k, nb_n, generator=gen) < keep_frac)
    C = torch.zeros(M, N, device=A.device, dtype=torch.float32)
    for nb in range(nb_n):
        ks = mask[:, nb].nonzero().flatten()
        if len(ks) == 0: continue
        Ab = torch.cat([A[:, k*block:(k+1)*block] for k in ks.tolist()], dim=1)
        Bb = torch.cat([B[k*block:(k+1)*block, nb*block:(nb+1)*block] for k in ks.tolist()], dim=0)
        C[:, nb*block:(nb+1)*block] = Ab @ Bb
    return C
for (M, N, K) in ((1024, 4096, 4096), (4096, 4096, 4096)):
    A = torch.randn(M, K, device=0, dtype=torch.bfloat16, generator=g)
    B = torch.randn(K, N, device=0, dtype=torch.bfloat16, generator=g) * 0.1
    t_dense = bench(lambda: A @ B)
    emit({'phase': 'p5', 'M': M, 'N': N, 'K': K, 'path': 'dense_bf16', 'ms': round(t_dense, 4)})
    # library BSR attempt
    try:
        from torch.sparse import to_sparse_bsr
        Bsp = to_sparse_bsr(B.float(), blocksize=(32, 32))
        t = bench(lambda: torch.mm(A.float(), Bsp))
        emit({'phase': 'p5', 'M': M, 'N': N, 'K': K, 'path': 'torch_bsr_denseB', 'ms': round(t, 4)})
    except Exception as ex:
        emit({'phase': 'p5', 'path': 'torch_bsr_denseB', 'error': str(ex)[:160]})
    for keep in (0.5, 0.25, 0.125, 0.0625):
        gg = torch.Generator(device='cpu').manual_seed(7)
        # rebuild cats outside timing? No: honest end-to-end includes gather; but mask fixed -> prebuild index lists
        t = bench(lambda: blocksparse_mm(A.float(), B.float(), 32, keep, gg), warmup=2, rounds=7)
        emit({'phase': 'p5', 'M': M, 'N': N, 'K': K, 'path': f'blockcat_keep{keep}', 'ms': round(t, 4),
              'vs_dense': round(t / t_dense, 3)})
    del A, B
    torch.cuda.empty_cache()

# ===== #8 ROCm-lane format ladder (compare vs Vulkan record in analysis) =====
for (M, N, K) in ((4096, 4096, 4096), (1024, 4096, 16384)):
    A32 = torch.randn(M, K, device=0, dtype=torch.float32, generator=g)
    B32 = torch.randn(K, N, device=0, dtype=torch.float32, generator=g) * 0.1
    ref = A32 @ B32
    lad = {}
    lad['fp32'] = (A32 @ B32, lambda: bench(lambda: A32 @ B32))
    lad['bf16'] = (A32.to(torch.bfloat16) @ B32.to(torch.bfloat16), lambda: bench(lambda: A32.to(torch.bfloat16) @ B32.to(torch.bfloat16)))
    lad['fp16'] = (A32.to(torch.float16) @ B32.to(torch.float16), lambda: bench(lambda: A32.to(torch.float16) @ B32.to(torch.float16)))
    try:
        sa = A32.abs().max() / 448.0; sb = B32.abs().max() / 448.0
        Aq = (A32 / sa).to(torch.float8_e4m3fn); Bq = (B32 / sb).to(torch.float8_e4m3fn)
        lad['fp8e4m3'] = (torch._scaled_mm(Aq, Bq.t().contiguous(), scale_a=sa, scale_b=sb, out_dtype=torch.float32),
                          lambda: bench(lambda: torch._scaled_mm(Aq, Bq.t().contiguous(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)))
    except Exception as ex:
        emit({'phase': 'p8', 'error': 'fp8: ' + str(ex)[:140]})
    try:
        sa8 = (A32.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        Ai = (A32 / sa8).round().clamp(-127, 127).to(torch.int8)
        sb8 = (B32.abs().max() / 127.0); Bi = (B32 / sb8).round().clamp(-127, 127).to(torch.int8)
        lad['int8'] = (torch._int_mm(Ai, Bi).float() * (sa8 * sb8),
                       lambda: bench(lambda: torch._int_mm(Ai, Bi)))
    except Exception as ex:
        emit({'phase': 'p8', 'error': 'int8: ' + str(ex)[:140]})
    for nm, (out, tf) in lad.items():
        emit({'phase': 'p8', 'M': M, 'N': N, 'K': K, 'format': nm,
              'rel_l2': round(rel_l2(out.float(), ref), 6), 'ms': round(tf(), 4)})
    del A32, B32, ref, lad
    torch.cuda.empty_cache()
print("TORCH_PART_DONE", flush=True)
"""
tp = os.path.join(WORK, 'g3_torch.py')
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
jf.close()
print('G3 DONE', flush=True)
_stop = True
