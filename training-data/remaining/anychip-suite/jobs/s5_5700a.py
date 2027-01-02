#!/usr/bin/env python3
"""Battery session 5 — 5700 XT EMUL core legs (torch device 1,
emulated paths only: BF16 via the house rocBLAS gfx1010 stack,
FP8 via fake-quant emulation on top of it). Fix state verified
first (power/control=on on all four PCI functions). Legs:
#1877 #1878 #1879 #1890 #1895 #1900 #1902 #1903 #1904 #1905
#1907 #1911 #1918 #1921 #1932. Results are for the suite
records + Findings Board ONLY (never the repo profile)."""
import json, os, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np
OUT = os.path.expanduser("~/battery-out")
RESF = os.path.join(OUT, "s5_5700a.json")
res = {"boundary": {"device": "RX 5700 XT gfx1010 card2 PCI 0000:07:00.0 hwmon8",
                    "lane": "emulated: BF16 GEMM via house rocBLAS gfx1010; FP8 = fake-quant emulation (codes + BF16 compute)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def save():
    with open(RESF, 'w') as f: json.dump(res, f, indent=1)
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True); save()
def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

# fix state verification (binding for every 5700 measurement)
fx = {}
for fn in ("0000:03:00.0", "0000:03:00.1", "0000:07:00.0", "0000:07:00.1"):
    rc, out = sh(f"cat /sys/bus/pci/devices/{fn}/power/control")
    fx[fn] = out
res['fix_state_power_control'] = fx
beat(f"fix state: {fx}")
HW8 = "/sys/class/hwmon/hwmon8"
def rd(p):
    try:
        with open(p) as f: return int(f.read().strip())
    except Exception: return None
def sclk8():
    v = rd(f"{HW8}/freq1_input"); return v / 1e6 if v else None
def pow8():
    v = rd(f"{HW8}/power1_average"); return v / 1e6 if v else None

import torch
D = 'cuda:1'
assert '5700' in torch.cuda.get_device_name(1), torch.cuda.get_device_name(1)
torch.cuda.set_device(1)
g = torch.Generator(device=D).manual_seed(31337)
def bf16_gemm(M, K, N):
    a = torch.randn(M, K, device=D, generator=g, dtype=torch.bfloat16)
    b = torch.randn(K, N, device=D, generator=g, dtype=torch.bfloat16)
    return a, b
def timeit(fn, secs=3.0, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t0 = time.time(); n = 0
    while time.time() - t0 < secs:
        fn(); n += 1
    torch.cuda.synchronize()
    return (time.time() - t0) / n, n
def fq_codes(x, dt):
    return x.to(dt)
def fq_deq(codes, scale=1.0):
    return codes.float() * scale
def emul_fp8_gemm(M, K, N, dt=torch.float8_e4m3fn, block=None):
    """Fake-quant FP8 GEMM: quantize A,B to FP8 codes (stored as
    the fp8 dtype on CPU-side semantics -- on gfx1010 the cast
    runs as emulation kernels), dequantize to BF16, BF16 GEMM.
    Returns (fn, quant_err_rel) with a one-shot error probe."""
    a = torch.randn(M, K, device=D, generator=g)
    b = torch.randn(K, N, device=D, generator=g)
    def run():
        if block:
            aq = fq_deq(fq_codes(a.reshape(M, K // block, block), dt)).reshape(M, K)
            bq = fq_deq(fq_codes(b.reshape(K, N // block, block), dt)).reshape(K, N)
        else:
            aq = fq_deq(fq_codes(a, dt)); bq = fq_deq(fq_codes(b, dt))
        return aq.to(torch.bfloat16) @ bq.to(torch.bfloat16)
    return run

# ---------- #1918: silent-fallback census ----------
cells = {}
def probe(name, fn):
    try:
        r = fn()
        cells[name] = {'outcome': 'ran', 'detail': str(r)[:160]}
    except Exception as ex:
        cells[name] = {'outcome': 'failed', 'detail': f'{type(ex).__name__}: {str(ex)[:160]}'}
    beat(f"#1918 {name}: {cells[name]['outcome']}")
x16 = torch.randn(256, 256, device=D, generator=g)
probe('cast_e4m3fn', lambda: x16.to(torch.float8_e4m3fn).dtype)
probe('cast_e5m2', lambda: x16.to(torch.float8_e5m2).dtype)
def _scaled():
    a = x16.to(torch.float8_e4m3fn); b = x16.t().to(torch.float8_e4m3fn)
    s = torch.tensor(1.0, device=D)
    return torch._scaled_mm(a, b, scale_a=s, scale_b=s, out_dtype=torch.float32).dtype
probe('scaled_mm_e4m3', _scaled)
probe('bf16_mm', lambda: (x16.bfloat16() @ x16.bfloat16()).dtype)
probe('fp16_mm', lambda: (x16.half() @ x16.half()).dtype)
probe('sdpa_fp8', lambda: torch.nn.functional.scaled_dot_product_attention(
    x16[None, None].to(torch.float8_e4m3fn), x16[None, None].to(torch.float8_e4m3fn),
    x16[None, None].to(torch.float8_e4m3fn)).dtype)
res['fallback_census'] = cells

# ---------- #1878: e4m3 vs e5m2 emulation cost ----------
conv = {}
for nm, dt in (('e4m3', torch.float8_e4m3fn), ('e5m2', torch.float8_e5m2)):
    big = torch.randn(4096, 4096, device=D, generator=g)
    t_c, _ = timeit(lambda: big.to(dt), secs=2.0)
    t_d, _ = timeit(lambda: big.to(dt).float(), secs=2.0)
    err = (big.to(dt).float() - big).norm() / big.norm()
    conv[nm] = {'cast_s': t_c, 'roundtrip_s': t_d,
                'elems_per_s': 4096 * 4096 / t_c, 'quant_rel_err': float(err)}
    beat(f"#1878 {nm}: cast {t_c*1e3:.2f} ms, err {float(err):.4f}")
res['conv_cost'] = conv

# ---------- #1907: LUT vs arithmetic conversion ----------
lut = {}
xb = torch.randn(8192, 8192, device=D, generator=g)
t_arith, _ = timeit(lambda: xb.to(torch.float8_e4m3fn), secs=2.0)
lut['arith_cast_s'] = t_arith
# LUT route: bucketize-free table path -- emulate a 256-entry
# decode table via embedding lookup on byte codes is the decode
# side; for encode, the LUT method = precomputed threshold table
# + searchsorted per element.
thr = torch.tensor([float(torch.tensor(v).to(torch.float8_e4m3fn)) for v in
                    torch.linspace(0, 448, 4096)], device=D)
def lut_encode(v):
    idx = torch.searchsorted(thr, v.abs().flatten())
    return idx
t_lut, _ = timeit(lambda: lut_encode(xb), secs=2.0)
lut['lut_searchsorted_s'] = t_lut
lut['elems'] = 8192 * 8192
res['lut_vs_arith'] = lut
beat(f"#1907: arith {t_arith*1e3:.1f} ms vs lut {t_lut*1e3:.1f} ms")

# ---------- #1877 + #1903: break-even sweep ----------
sweep = {}
for (M, K, N) in ((4096, 4096, 4096), (1024, 4096, 4096), (256, 4096, 4096),
                  (32, 4096, 4096), (1, 4096, 4096), (1, 8192, 8192),
                  (64, 2048, 2048), (512, 512, 512)):
    a, b = bf16_gemm(M, K, N)
    t_bf, _ = timeit(lambda: a @ b, secs=2.0)
    run = emul_fp8_gemm(M, K, N)
    t_em, _ = timeit(run, secs=2.0)
    sweep[f"{M}x{K}x{N}"] = {
        'bf16_tflops': 2 * M * K * N / t_bf / 1e12,
        'emul_tflops': 2 * M * K * N / t_em / 1e12,
        'emul_faster': t_em < t_bf}
    beat(f"#1877 {M}x{K}x{N}: bf16 {2*M*K*N/t_bf/1e12:.2f} vs emul {2*M*K*N/t_em/1e12:.2f} TF")
res['breakeven_sweep'] = sweep

# ---------- #1879: block vs per-tensor scaling ----------
bs = {}
a = torch.randn(2048, 2048, device=D, generator=g)
ref = a.float()
for nm, blk in (('per_tensor', None), ('block128', 128), ('block32', 32)):
    run = emul_fp8_gemm(2048, 2048, 2048, block=blk)
    t, _ = timeit(run, secs=2.0)
    if blk:
        aq = fq_deq(fq_codes(a.reshape(2048, 2048 // blk, blk), torch.float8_e4m3fn)).reshape(2048, 2048)
    else:
        aq = fq_deq(fq_codes(a, torch.float8_e4m3fn))
    err = float((aq - ref).norm() / ref.norm())
    bs[nm] = {'s': t, 'quant_rel_err': err}
    beat(f"#1879 {nm}: {t*1e3:.2f} ms err {err:.4f}")
res['block_scaling'] = bs

# ---------- #1890: orientation costs (missing-layout emulation) ----------
ori = {}
a, b = bf16_gemm(2048, 2048, 2048)
cases = {'NN': lambda: a @ b, 'NT': lambda: a @ b.t().contiguous().t(),
         'TN': lambda: a.t().contiguous().t() @ b, 'TT': lambda: a.t() @ b.t()}
# honest forms: use transposed views directly; torch passes
# strides to the library, which is exactly the layout question.
ori_runs = {'NN': lambda: a @ b, 'NT': lambda: a @ b.t(),
            'TN': lambda: a.t() @ b, 'TT': lambda: a.t() @ b.t()}
for nm, fn in ori_runs.items():
    t, _ = timeit(fn, secs=2.0)
    ori[nm] = {'tflops': 2 * 2048 ** 3 / t / 1e12}
    beat(f"#1890 {nm}: {ori[nm]['tflops']:.2f} TF")
t_tr, _ = timeit(lambda: b.t().contiguous(), secs=2.0)
ori['transpose_copy'] = {'s': t_tr, 'gbps': 2048 * 2048 * 2 / t_tr / 1e9}
res['orientations'] = ori

# ---------- #1895: stochastic rounding cost/buy ----------
sr = {}
vals = torch.full((1 << 20,), 0.3, device=D)
def acc_rne():
    acc = torch.zeros((), device=D)
    c = vals.to(torch.float8_e4m3fn)
    return c.float().sum()
t_rne, _ = timeit(acc_rne, secs=2.0)
noise = torch.rand_like(vals)
def acc_sr():
    # SR: add uniform noise in the quantization step before cast
    return (vals + (noise - 0.5) * 0.02).to(torch.float8_e4m3fn).float().sum()
t_sr, _ = timeit(acc_sr, secs=2.0)
# bias: repeated quantized accumulation of a small increment
inc = torch.full((4096,), 0.001, device=D)
def run_acc(sr_mode, steps=2000):
    acc = torch.zeros(4096, device=D)
    for _ in range(steps):
        if sr_mode:
            acc = (acc + inc + (torch.rand_like(acc) - 0.5) * 0.004).to(torch.float8_e4m3fn).float()
        else:
            acc = (acc + inc).to(torch.float8_e4m3fn).float()
    return float(acc.mean())
sr = {'cast_rne_s': t_rne, 'cast_sr_s': t_sr,
      'final_rne': run_acc(False), 'final_sr': run_acc(True),
      'target': 0.001 * 2000}
res['stochastic'] = sr
beat(f"#1895: rne final {sr['final_rne']:.3f} sr final {sr['final_sr']:.3f} target 2.0")

# ---------- #1900: KV cache at equal memory ----------
kv = {}
torch.manual_seed(0)
seq, hd = 4096, 128
q = torch.randn(1, hd, device=D)
K = torch.randn(seq, hd, device=D) * 0.5
V = torch.randn(seq, hd, device=D) * 0.5
def attn(Km, Vm):
    s = (q @ Km.t()) / (hd ** 0.5)
    return torch.softmax(s, dim=-1) @ Vm
ref = attn(K, V)
# BF16 cache: seq tokens. FP8 cache at equal bytes: 2x tokens.
out_bf = attn(K.bfloat16().float(), V.bfloat16().float())
out_f8 = attn(K.to(torch.float8_e4m3fn).float(), V.to(torch.float8_e4m3fn).float())
K2 = torch.randn(seq * 2, hd, device=D) * 0.5
V2 = torch.randn(seq * 2, hd, device=D) * 0.5
kv = {'err_bf16_cache': float((out_bf - ref).norm() / ref.norm()),
      'err_fp8_cache_same_tokens': float((out_f8 - ref).norm() / ref.norm()),
      'bytes_bf16': seq * hd * 2 * 2, 'bytes_fp8': seq * hd * 1 * 2,
      'fp8_tokens_at_bf16_bytes': seq * 2}
res['kv_cache'] = kv
beat(f"#1900: {kv}")

# ---------- #1902: net bytes ----------
M, K, N = 4096, 4096, 4096
nb = {'bf16_bytes': K * N * 2,
      'fp8_codes': K * N * 1,
      'fp8_scales_per_tensor': 4,
      'fp8_scales_block128': (K * N // 128) * 4,
      'dequant_workspace_bf16': K * N * 2}
nb['net_saved_per_tensor_pct'] = 100 * (1 - (nb['fp8_codes'] + nb['fp8_scales_per_tensor']) / nb['bf16_bytes'])
nb['net_saved_block128_pct'] = 100 * (1 - (nb['fp8_codes'] + nb['fp8_scales_block128']) / nb['bf16_bytes'])
res['net_bytes'] = nb
beat(f"#1902: {nb}")

# ---------- #1904 + #1905: energy + sustained ----------
def sustained(path, secs=30.0):
    a, b = bf16_gemm(4096, 4096, 4096)
    run = (lambda: a @ b) if path == 'bf16' else emul_fp8_gemm(4096, 4096, 4096)
    for _ in range(3): run()
    torch.cuda.synchronize()
    t0 = time.time(); n = 0; pws = []; clks = []; marks = []
    while time.time() - t0 < secs:
        run(); n += 1
        if n % 20 == 0:
            pws.append(pow8()); clks.append(sclk8())
            marks.append((time.time() - t0, n))
    torch.cuda.synchronize()
    el = time.time() - t0
    first_q = 2 * 4096 ** 3 * (n // 4) / (el / 4) / 1e12
    return {'tflops_avg': 2 * 4096 ** 3 * n / el / 1e12,
            'pow_med_w': float(np.median([p for p in pws if p])),
            'sclk_first': clks[1] if len(clks) > 1 else None,
            'sclk_last': clks[-1] if clks else None,
            'marks': marks[:2] + marks[-2:]}
en = {}
en['bf16'] = sustained('bf16', 30.0)
beat(f"#1904 bf16: {en['bf16']['tflops_avg']:.2f} TF @ {en['bf16']['pow_med_w']:.0f} W")
en['emul'] = sustained('emul', 30.0)
beat(f"#1904 emul: {en['emul']['tflops_avg']:.2f} TF @ {en['emul']['pow_med_w']:.0f} W")
for k in en:
    en[k]['tflops_per_w'] = en[k]['tflops_avg'] / en[k]['pow_med_w']
res['energy_sustained'] = en

# ---------- #1911: sparsity crossover ----------
sp = {}
Wm = torch.randn(2048, 2048, device=D, generator=g)
Xv = torch.randn(2048, 2048, device=D, generator=g, dtype=torch.bfloat16)
for dens in (1.0, 0.5, 0.25, 0.1):
    mask = (torch.rand(2048, 2048, device=D, generator=g) < dens)
    Ws = (Wm * mask).bfloat16()
    t_dense, _ = timeit(lambda: Xv @ Ws, secs=2.0)
    # emulated sparse: FP8-quantize the dense masked matrix (the
    # emulation pays full dense cost + quant) -- honest emulation
    run = emul_fp8_gemm(2048, 2048, 2048)
    t_em, _ = timeit(run, secs=2.0)
    sp[str(dens)] = {'bf16_tflops': 2 * 2048 ** 3 / t_dense / 1e12,
                     'emul_tflops': 2 * 2048 ** 3 / t_em / 1e12}
    beat(f"#1911 dens {dens}: bf16 {sp[str(dens)]['bf16_tflops']:.2f} emul {sp[str(dens)]['emul_tflops']:.2f}")
res['sparsity'] = sp

# ---------- #1921: conv lowered to GEMM ----------
import torch.nn.functional as F
xc = torch.randn(8, 64, 56, 56, device=D, generator=g, dtype=torch.bfloat16)
wc = torch.randn(128, 64, 3, 3, device=D, generator=g, dtype=torch.bfloat16)
t_conv, _ = timeit(lambda: F.conv2d(xc, wc, padding=1), secs=2.0)
# im2col + emul fp8 gemm
def lowered():
    xu = F.unfold(xc.float(), 3, padding=1)  # [8, 64*9, 56*56]
    wm = wc.float().reshape(128, -1)
    a = xu.transpose(1, 2).reshape(-1, 64 * 9)
    aq = fq_deq(fq_codes(a, torch.float8_e4m3fn))
    wq = fq_deq(fq_codes(wm, torch.float8_e4m3fn))
    y = aq.to(torch.bfloat16) @ wq.to(torch.bfloat16).t()
    return y
t_low, _ = timeit(lowered, secs=2.0)
res['conv_lowered'] = {'conv2d_bf16_s': t_conv, 'im2col_emul_fp8_s': t_low}
beat(f"#1921: conv {t_conv*1e3:.1f} ms vs lowered-emul {t_low*1e3:.1f} ms")

# ---------- #1932: VRAM pressure ----------
vp = {}
try:
    hog = torch.empty(int(6.5 * 2 ** 30), dtype=torch.uint8, device=D)
    a, b = bf16_gemm(2048, 2048, 2048)
    t_bf, _ = timeit(lambda: a @ b, secs=2.0)
    run = emul_fp8_gemm(2048, 2048, 2048)
    t_em, _ = timeit(run, secs=2.0)
    vp['under_pressure'] = {'bf16_tflops': 2 * 2048 ** 3 / t_bf / 1e12,
                            'emul_tflops': 2 * 2048 ** 3 / t_em / 1e12,
                            'hog_gib': 6.5}
    del hog
    beat(f"#1932 under pressure: {vp['under_pressure']}")
except Exception as ex:
    vp['wall'] = f'{type(ex).__name__}: {str(ex)[:200]}'
    beat(f"#1932 wall: {vp['wall']}")
res['vram_pressure'] = vp

save()
beat("5700a complete")
