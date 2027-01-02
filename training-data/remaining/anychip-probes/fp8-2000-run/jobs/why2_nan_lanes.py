import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY session 2: W13 (hip-intrinsic FP8 conversion NaN sign/payload sweep)
+ W14 (amax NaN behaviour by lane x granularity, with generated-code
inspection for the Triton lane). One job, results to JSON."""
import subprocess, time, json, struct
import numpy as np
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
os.makedirs(OUT, exist_ok=True)
W = os.path.expanduser('~/why-phase/nan')
os.makedirs(W, exist_ok=True)
res = {}

# ---------------- W13: NaN conversion sweep ----------------
PATTERNS = [
    (0x7FC00000, '+qNaN canon'), (0xFFC00000, '-qNaN canon'),
    (0x7FC00001, '+qNaN pay1'), (0xFFC00001, '-qNaN pay1'),
    (0x7FFFFFFF, '+qNaN maxpay'), (0xFFFFFFFF, '-qNaN maxpay'),
    (0x7F800001, '+sNaN min'), (0xFF800001, '-sNaN min'),
    (0x7FBFFFFF, '+sNaN max'), (0xFFBFFFFF, '-sNaN max'),
    (0x7F800000, '+Inf'), (0xFF800000, '-Inf'),
    (0x3F800000, '+1.0'), (0xBF800000, '-1.0'),
    (0x43E00000, '+448'), (0xC3E00000, '-448'),
    (0x47600000, '+57344'), (0xC7600000, '-57344'),
]
bits = [p for p, _ in PATTERNS]
names = [n for _, n in PATTERNS]

CPP = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
__global__ void ke4(const float* x, unsigned char* o, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ __hip_fp8_e4m3 v(x[i]); o[i]=v.__x; } }
__global__ void ke5(const float* x, unsigned char* o, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ __hip_fp8_e5m2 v(x[i]); o[i]=v.__x; } }
int main(int argc, char** argv){
    FILE* f = fopen(argv[1], "rb"); uint32_t buf[64]; int n = fread(buf, 4, 64, f); fclose(f);
    float* dx; unsigned char* d4; unsigned char* d5;
    hipMalloc(&dx, n*4); hipMalloc(&d4, n); hipMalloc(&d5, n);
    hipMemcpy(dx, buf, n*4, hipMemcpyHostToDevice);
    ke4<<<1, 64>>>(dx, d4, n); ke5<<<1, 64>>>(dx, d5, n);
    hipError_t e = hipDeviceSynchronize(); if(e) { printf("HIPERR %s\n", hipGetErrorString(e)); return 1; }
    unsigned char h4[64], h5[64];
    hipMemcpy(h4, d4, n, hipMemcpyDeviceToHost); hipMemcpy(h5, d5, n, hipMemcpyDeviceToHost);
    for(int i=0;i<n;i++) printf("%08x %02x %02x\n", buf[i], h4[i], h5[i]);
    return 0;
}
'''
# optional raw-builtin arm: only if it compiles
CPP_PK = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
__global__ void kpk(const float* x, unsigned int* o, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ o[i] = __builtin_amdgcn_cvt_pk_fp8_f32(x[i], 0.0f, 0, false); } }
int main(){ return 0; }
'''
with open(f'{W}/nan_conv.cpp', 'w') as fh: fh.write(CPP)
with open(f'{W}/in.bin', 'wb') as fh: fh.write(struct.pack('<18I', *bits))
r = subprocess.run(f'cd {W} && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 nan_conv.cpp -o nan_conv 2>&1 | head -20',
                   shell=True, capture_output=True, text=True)
hb(f'hipcc: {r.stdout.strip()[:200]}')
r = subprocess.run(f'{W}/nan_conv {W}/in.bin', shell=True, capture_output=True, text=True)
hip_rows = {}
for line in r.stdout.strip().splitlines():
    p = line.split()
    if len(p) == 3:
        hip_rows[int(p[0], 16)] = (int(p[1], 16), int(p[2], 16))
hb(f'hip-intrinsic rows: {len(hip_rows)} stderr={r.stderr.strip()[:120]}')
with open(f'{W}/pk_probe.cpp', 'w') as fh: fh.write(CPP_PK)
rpk = subprocess.run(f'cd {W} && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -c pk_probe.cpp -o pk_probe.o 2>&1 | head -6',
                     shell=True, capture_output=True, text=True)
res['raw_builtin_cvt_pk_compiles'] = (rpk.returncode == 0 and 'error' not in rpk.stdout)
res['raw_builtin_probe_out'] = rpk.stdout.strip()[:300]
hb(f'raw builtin compiles: {res["raw_builtin_cvt_pk_compiles"]}')

import torch
assert '9070' in torch.cuda.get_device_name(0)
bits_t = torch.tensor(bits, dtype=torch.int64).to(torch.int32)
xf = bits_t.view(torch.float32).cuda()
w13 = []
for fmt, dt in (('e4m3fn', torch.float8_e4m3fn), ('e5m2', torch.float8_e5m2)):
    tb = xf.to(dt).view(torch.uint8).cpu().tolist()
    import triton, triton.language as tl
    out = torch.empty(len(bits), dtype=torch.uint8, device='cuda')
    @triton.jit
    def kcast(x_ptr, o_ptr, FMT: tl.constexpr):
        i = tl.program_id(0)
        v = tl.load(x_ptr + i)
        if FMT == 0:
            b = v.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        else:
            b = v.to(tl.float8e5).to(tl.uint8, bitcast=True)
        tl.store(o_ptr + i, b)
    kcast[(len(bits),)](xf, out, 0 if fmt == 'e4m3fn' else 1)
    trb = out.cpu().tolist()
    for j, nm in enumerate(names):
        w13.append(dict(pattern=nm, bits=f'{bits[j]:08x}', fmt=fmt,
                        hip=f'{hip_rows.get(bits[j], (None,None))[0 if fmt=="e4m3fn" else 1]:02x}' if bits[j] in hip_rows else None,
                        torch=f'{tb[j]:02x}', triton=f'{trb[j]:02x}'))
res['w13'] = w13
hb('W13 lanes done')

# ---------------- W14: amax NaN by lane x granularity ----------------
def isn(x): return bool(np.isnan(np.float64(x)))
rng = np.random.default_rng(5)
base = rng.standard_normal(4096).astype(np.float32) * 2.0
clean_max = float(np.max(base))
variants = {}
for pos in (0, 777, 4095):
    v = base.copy(); v[pos] = np.float32(np.nan); variants[f'nan@{pos}'] = v
v = base.copy(); v[777] = np.float32(-np.nan); variants['-nan@777'] = v
v = base.copy(); v[777] = np.float32(np.inf); variants['+inf@777'] = v

w14 = {'clean_max': clean_max, 'lanes': {}}
# numpy lane
nl = {}
for vn, v in variants.items():
    nl[vn] = dict(pertensor_nan=isn(np.max(v)),
                 block32_nan_share=float(np.mean([isn(x) for x in np.max(v.reshape(-1, 32), axis=1)])),
                 block128_nan_share=float(np.mean([isn(x) for x in np.max(v.reshape(-1, 128), axis=1)])),
                 row64_nan_rows=int(np.sum([isn(x) for x in np.max(v.reshape(64, 64), axis=1)])))
w14['lanes']['numpy'] = nl
hb('W14 numpy lane done')

# torch CPU lane (child, no CUDA)
cpu_code = r'''
import torch, numpy as np, json
rng = np.random.default_rng(5)
base = (rng.standard_normal(4096).astype(np.float32) * 2.0)
variants = {}
for pos in (0, 777, 4095):
    v = base.copy(); v[pos] = np.float32(np.nan); variants[f"nan@{pos}"] = v
v = base.copy(); v[777] = np.float32(-np.nan); variants["-nan@777"] = v
v = base.copy(); v[777] = np.float32(np.inf); variants["+inf@777"] = v
out = {}
for vn, v in variants.items():
    t = torch.from_numpy(v)
    out[vn] = dict(pertensor_nan=bool(torch.isnan(torch.amax(t)).item()),
                   block32_nan_share=float(torch.isnan(torch.amax(t.reshape(-1,32), dim=1)).float().mean().item()),
                   block128_nan_share=float(torch.isnan(torch.amax(t.reshape(-1,128), dim=1)).float().mean().item()),
                   row64_nan_rows=int(torch.isnan(torch.amax(t.reshape(64,64), dim=1)).sum().item()))
print("CPUJSON " + json.dumps(out))
'''
r = subprocess.run([sys.executable, '-c', cpu_code], capture_output=True, text=True,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
for line in r.stdout.splitlines():
    if line.startswith('CPUJSON '):
        w14['lanes']['torch_cpu'] = json.loads(line[8:])
hb(f'W14 torch-cpu lane done (rc={r.returncode}) {r.stderr.strip()[-200:] if r.returncode else ""}')

# torch GPU lanes
gl = {}
for vn, v in variants.items():
    t = torch.from_numpy(v).cuda()
    gl[vn] = dict(pertensor_nan=bool(torch.isnan(torch.amax(t)).item()),
                  block32_nan_share=float(torch.isnan(torch.amax(t.reshape(-1, 32), dim=1)).float().mean().item()),
                  block128_nan_share=float(torch.isnan(torch.amax(t.reshape(-1, 128), dim=1)).float().mean().item()),
                  row64_nan_rows=int(torch.isnan(torch.amax(t.reshape(64, 64), dim=1)).sum().item()))
w14['lanes']['torch_gpu'] = gl
hb('W14 torch-gpu lane done')

# Triton lane + generated-code inspection
import triton, triton.language as tl
@triton.jit
def kamax(x_ptr, o_ptr):
    offs = tl.arange(0, 4096)
    v = tl.load(x_ptr + offs)
    tl.store(o_ptr, tl.max(v, axis=0))
tl_l = {}
asm_txt = ''
for vn, v in variants.items():
    t = torch.from_numpy(v).cuda()
    o = torch.empty(1, dtype=torch.float32, device='cuda')
    h = kamax[(1,)](t, o)
    tl_l[vn] = dict(pertensor_nan=bool(torch.isnan(o).item()), val=float(o.item()) if not torch.isnan(o).item() else None)
    if not asm_txt:
        try:
            asm_txt = h.asm.get('llir', '') + '\n' + h.asm.get('amdgcn', '')
        except Exception as e:
            asm_txt = f'ASM-ACCESS-FAILED {e}'
w14['lanes']['triton_gpu'] = tl_l
import re
w14['triton_codegen'] = dict(
    has_llvm_maximum='llvm.maximum' in asm_txt or 'Maximum' in asm_txt,
    has_llvm_maxnum='llvm.maxnum' in asm_txt,
    has_ocml_fmax='ocml_fmax' in asm_txt or '__ocml_fmax' in asm_txt,
    max_instrs=sorted(set(re.findall(r'v_max\S*', asm_txt)))[:8],
    snippet=[ln.strip()[:140] for ln in asm_txt.splitlines() if ('max' in ln.lower() and ('call' in ln or 'v_max' in ln))][:6])
res['w14'] = w14
hb('W14 triton lane + codegen done')

with open(f'{OUT}/why2_nan.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_nan.json')
print('DONE')
