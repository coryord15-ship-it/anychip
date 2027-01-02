import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Zero-blocked #268 (ACCUM): torch _scaled_mm vs hipBLASLt direct,
bitwise, identical e4m3 inputs + per-tensor scales. hipBLASLt side is a
dedicated program modelled on batchbench's proven FP8 TN construction
(same layouts, scale pointers, heuristic pick), reading the exact code
bytes torch uses and dumping raw output buffers.
Plus W14 addendum: extra torch amax constructions (hunting #126)."""
import subprocess, time, json
import numpy as np
import torch
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
W = os.path.expanduser('~/why-phase/n268')
os.makedirs(W, exist_ok=True)
assert '9070' in torch.cuda.get_device_name(0)
res = {}

CPP = r'''
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
// args: dir M N K sa sb outtype(0=fp32,1=bf16) outfile
int main(int argc, char** argv){
    setenv("TENSILE_AUTO_GSU_ALGO","1",0);
    const char* dir=argv[1]; long M=atol(argv[2]), N=atol(argv[3]), K=atol(argv[4]);
    float sa=atof(argv[5]), sb=atof(argv[6]); int otype=atoi(argv[7]); const char* outp=argv[8];
    int ndev=0; hipGetDeviceCount(&ndev); int dev=-1;
    for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
        if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; break; } }
    if(dev<0){ fprintf(stderr,"no 9070\n"); return 3; } hipSetDevice(dev);
    char pa[512], pb[512]; snprintf(pa,512,"%s/A.bin",dir); snprintf(pb,512,"%s/B.bin",dir);
    std::vector<unsigned char> hA((size_t)M*K), hB((size_t)K*N);
    FILE* f=fopen(pa,"rb"); if(fread(hA.data(),1,hA.size(),f)!=hA.size()) return 4; fclose(f);
    f=fopen(pb,"rb"); if(fread(hB.data(),1,hB.size(),f)!=hB.size()) return 4; fclose(f);
    void *dA,*dB,*dSA,*dSB,*dD,*ws;
    hipMalloc(&dA,hA.size()); hipMalloc(&dB,hB.size()); hipMalloc(&dSA,4); hipMalloc(&dSB,4);
    size_t osz = otype==0?4:2; hipMalloc(&dD,(size_t)M*N*osz); hipMalloc(&ws,(size_t)256<<20);
    hipMemcpy(dA,hA.data(),hA.size(),hipMemcpyHostToDevice);
    hipMemcpy(dB,hB.data(),hB.size(),hipMemcpyHostToDevice);
    hipMemcpy(dSA,&sa,4,hipMemcpyHostToDevice); hipMemcpy(dSB,&sb,4,hipMemcpyHostToDevice);
    hipblasLtHandle_t H; hipblasLtCreate(&H);
    hipblasLtMatmulDesc_t op; hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F);
    hipblasOperation_t oa=HIPBLAS_OP_T, ob=HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&oa,sizeof(oa));
    hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&ob,sizeof(ob));
    void* pA=dSA; void* pB=dSB;
    hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,&pA,sizeof(pA));
    hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,&pB,sizeof(pB));
    hipblasLtMatrixLayout_t la,lb,lc;
    hipblasLtMatrixLayoutCreate(&la,HIP_R_8F_E4M3,K,M,K);
    hipblasLtMatrixLayoutCreate(&lb,HIP_R_8F_E4M3,K,N,K);
    hipblasLtMatrixLayoutCreate(&lc,otype==0?HIP_R_32F:HIP_R_16BF,M,N,M);
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    uint64_t wsb=(uint64_t)256<<20;
    hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsb,sizeof(wsb));
    hipblasLtMatmulHeuristicResult_t hr[8]; int nres=0;
    auto st=hipblasLtMatmulAlgoGetHeuristic(H,op,la,lb,lc,lc,pref,1,hr,&nres);
    if(st||!nres){ printf("HEURISTIC FAIL %d\n",(int)st); return 5; }
    printf("pick idx %d\n", hipblaslt_ext::getIndexFromAlgo(hr[0].algo)); fflush(stdout);
    float alpha=1.f, beta=0.f;
    st=hipblasLtMatmul(H,op,&alpha,dA,la,dB,lb,&beta,dD,lc,dD,lc,&hr[0].algo,ws,(size_t)256<<20,0);
    if(st){ printf("MATMUL FAIL %d\n",(int)st); return 6; }
    hipDeviceSynchronize();
    std::vector<unsigned char> hD((size_t)M*N*osz);
    hipMemcpy(hD.data(),dD,hD.size(),hipMemcpyDeviceToHost);
    f=fopen(outp,"wb"); fwrite(hD.data(),1,hD.size(),f); fclose(f);
    printf("WROTE %s\n", outp);
    return 0;
}
'''
with open(f'{W}/n268.cpp', 'w') as fh: fh.write(CPP)
r = subprocess.run(f'cd {W} && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 n268.cpp -o n268 -lhipblaslt > build.log 2>&1; echo RC=$?; tail -2 build.log',
                   shell=True, capture_output=True, text=True)
hb('build: ' + r.stdout.strip().replace('\n', ' | ')[:200])

def run_shape(M, N, K, sa, sb, tag):
    g = torch.Generator(device='cuda').manual_seed(42 + M + K)
    a_f = torch.randn(M, K, device='cuda', generator=g) * 3.0
    bt_f = torch.randn(N, K, device='cuda', generator=g) * 2.0
    A = (a_f / sa).to(torch.float8_e4m3fn)                    # (M,K) row-major
    B = (bt_f / sb).to(torch.float8_e4m3fn).t()               # (K,N) col-major view of (N,K) storage
    assert A.is_contiguous() and not B.is_contiguous()
    a_bytes = A.view(torch.uint8).cpu().numpy().tobytes()
    b_bytes = B.t().contiguous().view(torch.uint8).cpu().numpy().tobytes()  # storage bytes of B (N,K)
    # NOTE: B.t().contiguous() reproduces B's storage exactly (B storage IS (N,K) row-major)
    with open(f'{W}/A.bin', 'wb') as fh: fh.write(a_bytes)
    with open(f'{W}/B.bin', 'wb') as fh: fh.write(b_bytes)
    sa_t = torch.tensor([sa], device='cuda'); sb_t = torch.tensor([sb], device='cuda')
    entry = {'M': M, 'N': N, 'K': K, 'sa': sa, 'sb': sb}
    ref64 = ((A.view(torch.uint8).cpu().numpy().astype(np.uint8), None))
    # FP64 reference via dequantised doubles
    A_dq = A.float().double().cpu().numpy() * sa
    B_dq = B.float().double().cpu().numpy() * sb
    ref = A_dq @ B_dq
    for otype, odt in ((0, torch.float32), (1, torch.bfloat16)):
        outp = f'{W}/hip_out_{tag}_{otype}.bin'
        rr = subprocess.run(f'{W}/n268 {W} {M} {N} {K} {sa} {sb} {otype} {outp}',
                            shell=True, capture_output=True, text=True)
        pick = [ln for ln in rr.stdout.splitlines() if 'pick' in ln or 'FAIL' in ln]
        t_out = torch._scaled_mm(A, B, scale_a=sa_t, scale_b=sb_t, out_dtype=odt)
        if otype == 0:
            hip = np.frombuffer(open(outp, 'rb').read(), dtype=np.float32).reshape(N, M).T.copy()
            tor = t_out.float().cpu().numpy()
            hb_b = hip.view(np.int32); tb_b = tor.view(np.int32)
            hip_f = hip
        else:
            hb_b = np.frombuffer(open(outp, 'rb').read(), dtype=np.uint16).reshape(N, M).T.copy()
            tb_b = t_out.view(torch.int16).cpu().numpy().astype(np.uint16)
            hip_f = (hb_b.astype(np.uint32) << 16).view(np.float32)
            tor = t_out.float().cpu().numpy()
        diff = hb_b != tb_b
        entry[f'otype{otype}'] = dict(
            pick=pick, ndiff=int(diff.sum()), total=int(diff.size),
            pct_diff=float(100.0 * diff.mean()),
            max_abs_delta=float(np.abs(hip_f - tor).max()),
            hip_rel_l2=float(np.linalg.norm(hip_f - ref) / np.linalg.norm(ref)),
            torch_rel_l2=float(np.linalg.norm(tor - ref) / np.linalg.norm(ref)))
        hb(f'{tag} otype={otype}: {entry[f"otype{otype}"]}')
    return entry

res['shapes'] = [
    run_shape(128, 128, 4096, 0.0137, 0.0211, 's1'),
    run_shape(256, 256, 2048, 0.0137, 0.0211, 's2'),
    run_shape(1024, 1024, 1024, 0.0137, 0.0211, 's3'),
    run_shape(128, 128, 4096, 1.0, 1.0, 's1unit'),
]

# ---- W14 addendum: extra torch amax constructions ----
rng = np.random.default_rng(5)
base = (rng.standard_normal(4096).astype(np.float32) * 2.0)
v = base.copy(); v[777] = np.float32(np.nan)
t = torch.from_numpy(v).cuda()
t2 = t.reshape(64, 64)
extra = {
    'torch.max_dim_values': bool(torch.isnan(torch.max(t2, dim=1).values).sum().item() == 1),
    'amax_transposed_view': int(torch.isnan(t2.t().amax(dim=0)).sum().item()),
    'amax_abs': bool(torch.isnan(torch.amax(t.abs())).item()),
    'amax_bf16': bool(torch.isnan(torch.amax(t.to(torch.bfloat16))).item()),
    'amax_keepdim_block32': int(torch.isnan(t.reshape(-1, 32).amax(dim=1, keepdim=True)).sum().item()),
    'amax_fp16': bool(torch.isnan(torch.amax(t.to(torch.float16))).item()),
    'amax_slice_strided': bool(torch.isnan(torch.amax(torch.cat([t, t])[:4096])).item()),
}
res['w14_extra'] = extra
hb(f'W14 extra: {extra}')

with open(f'{OUT}/why2_268.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_268.json')
print('DONE')
