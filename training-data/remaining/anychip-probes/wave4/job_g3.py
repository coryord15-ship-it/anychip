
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
cpp = zlib.decompress(base64.b64decode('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')).decode()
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
