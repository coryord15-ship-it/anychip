import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W25 (torch): Inf scale x zero patterns - which stage applies
the scale. WHY W24 (HIP): output aliased onto operand A at 1024^3 -
NaN pattern mapped by tile against the overwrite frontier."""
import subprocess, time, json, os
import torch
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
assert '9070' in torch.cuda.get_device_name(0)
OUT = os.path.expanduser('~/fp8-2000-run-out')
res = {}

# ---------------- W25 ----------------
torch.manual_seed(5)
M = N = 256; K = 1024
A = (torch.randn(M, K, device='cuda') * 0.5)
B = (torch.randn(N, K, device='cuda') * 0.5)  # stored (N,K); GEMM uses B.t() = (K,N)
def run(a, b, sa_v):
    a8 = a.to(torch.float8_e4m3fn)
    b8 = b.to(torch.float8_e4m3fn)
    sa = torch.tensor([sa_v], device='cuda'); sb = torch.tensor([1.0], device='cuda')
    return torch._scaled_mm(a8, b8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
def describe(tag, out):
    nan = torch.isnan(out); inf = torch.isinf(out)
    rows = torch.nonzero(nan.any(dim=1)).flatten().tolist()
    cols = torch.nonzero(nan.any(dim=0)).flatten().tolist()
    res[tag] = {'nan': int(nan.sum()), 'inf': int(inf.sum()), 'nan_rows': rows[:8], 'nan_cols': cols[:8]}
    hb(f'W25 {tag}: nan={res[tag]["nan"]} inf={res[tag]["inf"]} rows={rows[:6]} cols={cols[:6]}')
# orientation control: zero column of the output at n=7 via B row 7 = 0
Bz = B.clone(); Bz[7, :] = 0
describe('ctrl_zeroB_row7_sa1', run(A, Bz, 1.0))
describe('inf_zeroB_row7', run(A, Bz, float('inf')))
Az = A.clone(); Az[3, :] = 0
describe('inf_zeroA_row3', run(Az, B, float('inf')))
Bi = B.clone(); Bi[50:82, 100:132] = 0
describe('inf_B_interior_block', run(A, Bi, float('inf')))
Ac = A.clone(); Ac[5, :] = torch.tensor([1.0, -1.0] * (K // 2), device='cuda')
Bc = B.clone(); Bc[9, :] = 1.0
oc = run(Ac, Bc, float('inf'))
describe('inf_cancel_dot_5_9', oc)
res['cancel_nan_at_5_9'] = bool(torch.isnan(oc[5, 9]))
describe('huge1e30_zeroB_row7', run(A, Bz, 1e30))

# ---------------- W24 ----------------
SRC = r'''
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
static const int M = 1024, N = 1024, K = 1024;
void gemm(hipblasLtHandle_t H, void* dA, void* dB, void* dD, void* sA, void* sB, void* ws) {
    hipblasLtMatmulDesc_t op; hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipblasOperation_t oa = HIPBLAS_OP_T, ob = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &oa, sizeof(oa));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof(ob));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
    hipblasLtMatrixLayout_t la, lb, lc;
    hipblasLtMatrixLayoutCreate(&la, HIP_R_8F_E4M3, K, M, K);
    hipblasLtMatrixLayoutCreate(&lb, HIP_R_8F_E4M3, K, N, K);
    hipblasLtMatrixLayoutCreate(&lc, HIP_R_16BF, M, N, M);
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    uint64_t wsb = (uint64_t)256 << 20;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
    hipblasLtMatmulHeuristicResult_t hr[4]; int nres = 0;
    hipblasLtMatmulAlgoGetHeuristic(H, op, la, lb, lc, lc, pref, 1, hr, &nres);
    float alpha = 1.f, beta = 0.f;
    hipblasLtMatmul(H, op, &alpha, dA, la, dB, lb, &beta, dD, lc, dD, lc, &hr[0].algo, ws, (size_t)256 << 20, 0);
    hipDeviceSynchronize();
    hipblasLtMatmulDescDestroy(op); hipblasLtMatmulPreferenceDestroy(pref);
}
int main() {
    setenv("TENSILE_AUTO_GSU_ALGO", "1", 0);
    int ndev = 0; hipGetDeviceCount(&ndev); int dev = -1;
    for (int i = 0; i < ndev; i++) { hipDeviceProp_t pr; hipGetDeviceProperties(&pr, i);
        if (std::string(pr.name).find("9070 XT") != std::string::npos) { dev = i; break; } }
    hipSetDevice(dev);
    std::vector<unsigned char> hA((size_t)M * K), hB((size_t)K * N);
    srand(7);
    for (auto& x : hA) x = rand() % 96 + 16;   // finite e4m3 codes, no NaN/Inf codes
    for (auto& x : hB) x = rand() % 96 + 16;
    void *dB, *sA, *sB, *ws, *dRef, *dAlias;
    hipMalloc(&dB, hB.size()); hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice);
    hipMalloc(&sA, 4); hipMalloc(&sB, 4); hipMalloc(&ws, (size_t)256 << 20);
    float one = 1.0f; hipMemcpy(sA, &one, 4, hipMemcpyHostToDevice); hipMemcpy(sB, &one, 4, hipMemcpyHostToDevice);
    hipblasLtHandle_t H; hipblasLtCreate(&H);
    // clean run
    void* dA; hipMalloc(&dA, hA.size()); hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice);
    hipMalloc(&dRef, (size_t)M * N * 2);
    gemm(H, dA, dB, dRef, sA, sB, ws);
    // aliased run: one 2MB buffer; A in the first 1MB; D written at the same base
    hipMalloc(&dAlias, (size_t)M * N * 2);
    hipMemcpy(dAlias, hA.data(), hA.size(), hipMemcpyHostToDevice);
    gemm(H, dAlias, dB, dAlias, sA, sB, ws);
    std::vector<unsigned short> hRef((size_t)M * N), hAl((size_t)M * N);
    hipMemcpy(hRef.data(), dRef, (size_t)M * N * 2, hipMemcpyDeviceToHost);
    hipMemcpy(hAl.data(), dAlias, (size_t)M * N * 2, hipMemcpyDeviceToHost);
    auto isNan = [](unsigned short u) { return (u & 0x7f80) == 0x7f80 && (u & 0x007f) != 0; };
    long nanAl = 0, wrongFinite = 0, same = 0;
    printf("TILEMAP (8x8 tiles of 128): per-tile NaN counts in aliased output\n");
    for (int tm = 0; tm < 8; tm++) {
        for (int tn = 0; tn < 8; tn++) {
            long c = 0;
            for (int i = 0; i < 128; i++) for (int j = 0; j < 128; j++) {
                size_t p = (size_t)(tm * 128 + i) * N + (tn * 128 + j);
                if (isNan(hAl[p])) c++;
            }
            printf("%6ld", c);
        }
        printf("\n");
    }
    for (size_t p = 0; p < (size_t)M * N; p++) {
        if (isNan(hAl[p])) nanAl++;
        else if (hAl[p] != hRef[p]) wrongFinite++;
        else same++;
    }
    printf("TOTAL nan=%ld wrongFinite=%ld same=%ld refNan=%ld\n", nanAl, wrongFinite, same,
           [&]{ long c = 0; for (auto u : hRef) if (isNan(u)) c++; return c; }());
    return 0;
}
'''
os.makedirs(os.path.expanduser('~/why-phase/w24'), exist_ok=True)
open(os.path.expanduser('~/why-phase/w24/w24.cpp'), 'w').write(SRC)
r = subprocess.run('cd ~/why-phase/w24 && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 w24.cpp -o w24 -lhipblaslt > build.log 2>&1; echo RC=$?; grep -E "error" build.log | head -5',
                   shell=True, capture_output=True, text=True)
hb('W24 build: ' + (r.stdout + r.stderr)[-300:])
r = subprocess.run('cd ~/why-phase/w24 && ./w24', shell=True, capture_output=True, text=True, timeout=600)
hb('W24 run:\n' + r.stdout[-1600:] + r.stderr[-200:])
res['w24_raw'] = r.stdout
with open(f'{OUT}/why2_w25w24.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w25w24.json')
print('DONE')
