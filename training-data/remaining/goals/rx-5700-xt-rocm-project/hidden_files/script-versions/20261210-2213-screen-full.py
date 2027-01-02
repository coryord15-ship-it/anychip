#!/usr/bin/env python3
"""Screen SHIPPED hipBLASLt algorithms at the band sizes (bypass plan
step 1). For each M in {512,640,768,896,1024}, N=K=2048, FP16:
enumerate the heuristic candidates, time each, report the default
(result[0], what apps get) vs the best. Device pinned by arch name.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"

CPP = r'''
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("HB ERR %d @%d\n",(int)s,__LINE__); fflush(stdout); return 1; } }while(0)
#define HK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(e), __LINE__); fflush(stdout); return 1; } }while(0)

static void algo_id(const hipblasLtMatmulAlgo_t& a, char* buf, size_t n){
    unsigned char b[16];
    memcpy(b, &a, sizeof(b) < sizeof(a) ? sizeof(b) : sizeof(a));
    snprintf(buf, n, "%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x",
             b[0],b[1],b[2],b[3],b[4],b[5],b[6],b[7],b[8],b[9],b[10],b[11],b[12],b[13],b[14],b[15]);
}

int main(){
    int ndev = 0; HK(hipGetDeviceCount(&ndev));
    int dev = -1;
    for(int i = 0; i < ndev; i++){
        hipDeviceProp_t p; HK(hipGetDeviceProperties(&p, i));
        printf("DEV %d %s arch=%s\n", i, p.name, p.gcnArchName); fflush(stdout);
        if(strstr(p.gcnArchName, "gfx1201")) dev = i;
    }
    if(dev < 0){ printf("NO_GFX1201\n"); return 2; }
    HK(hipSetDevice(dev));
    printf("USING_DEV %d\n", dev); fflush(stdout);

    hipblasLtHandle_t h; CK(hipblasLtCreate(&h));
    struct Shape { int M, N, K; };
    std::vector<Shape> shapes;
    for(int nk = 0; nk < 2; nk++){
        int NK = nk == 0 ? 2048 : 4096;
        for(int M = 128; M <= 8192; M += 128) shapes.push_back({M, NK, NK});
    }
    const size_t MAXWS = (size_t)1 << 29;
    void* dws = nullptr; HK(hipMalloc(&dws, MAXWS));

    for(size_t mi = 0; mi < shapes.size(); mi++){
        int M = shapes[mi].M, N = shapes[mi].N, K = shapes[mi].K;
        printf("PROGRESS shape=%zu total=%zu\n", mi + 1, shapes.size()); fflush(stdout);
        hipblasLtMatmulDesc_t desc; CK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        hipblasOperation_t opN = HIPBLAS_OP_N;
        CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        hipblasLtMatrixLayout_t A, B, C, D;
        CK(hipblasLtMatrixLayoutCreate(&A, HIP_R_16F, M, K, M));
        CK(hipblasLtMatrixLayoutCreate(&B, HIP_R_16F, K, N, K));
        CK(hipblasLtMatrixLayoutCreate(&C, HIP_R_16F, M, N, M));
        CK(hipblasLtMatrixLayoutCreate(&D, HIP_R_16F, M, N, M));
        void *dA, *dB, *dC, *dD;
        HK(hipMalloc(&dA, (size_t)M*K*2)); HK(hipMalloc(&dB, (size_t)K*N*2));
        HK(hipMalloc(&dC, (size_t)M*N*2)); HK(hipMalloc(&dD, (size_t)M*N*2));
        HK(hipMemset(dA, 0x3c, (size_t)M*K*2)); HK(hipMemset(dB, 0x3c, (size_t)K*N*2));
        HK(hipMemset(dC, 0, (size_t)M*N*2)); HK(hipMemset(dD, 0, (size_t)M*N*2));

        hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
        size_t ws = MAXWS;
        CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
        const int REQ = 1024;
        std::vector<hipblasLtMatmulHeuristicResult_t> res(REQ);
        int cnt = 0;
        CK(hipblasLtMatmulAlgoGetHeuristic(h, desc, A, B, C, D, pref, REQ, res.data(), &cnt));
        printf("SIZE M=%d N=%d K=%d candidates=%d\n", M, N, K, cnt); fflush(stdout);

        float alpha = 1.0f, beta = 0.0f;
        double best = -1; int besti = -1; char bestid[40] = "";
        double deflt = -1;
        int timed = 0, failed = 0;
        struct Top { double tf; int idx; char id[40]; };
        std::vector<Top> tops;
        for(int i = 0; i < cnt; i++){
            if(res[i].state != HIPBLAS_STATUS_SUCCESS){ failed++; continue; }
            hipblasLtMatmulAlgo_t algo = res[i].algo;
            size_t need = res[i].workspaceSize;
            if(need > MAXWS){ failed++; continue; }
            hipStream_t stream = 0;
            auto st = hipblasLtMatmul(h, desc, &alpha, dA, A, dB, B, &beta, dC, C, dD, D, &algo, dws, need, stream);
            if(st != HIPBLAS_STATUS_SUCCESS){ failed++; continue; }
            HK(hipDeviceSynchronize());
            hipEvent_t e0, e1; HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
            const int REPS = 30;
            HK(hipEventRecord(e0, stream));
            for(int r = 0; r < REPS; r++){
                st = hipblasLtMatmul(h, desc, &alpha, dA, A, dB, B, &beta, dC, C, dD, D, &algo, dws, need, stream);
                if(st != HIPBLAS_STATUS_SUCCESS) break;
            }
            HK(hipEventRecord(e1, stream));
            HK(hipEventSynchronize(e1));
            float ms = 0; HK(hipEventElapsedTime(&ms, e0, e1));
            HK(hipEventDestroy(e0)); HK(hipEventDestroy(e1));
            if(st != HIPBLAS_STATUS_SUCCESS){ failed++; continue; }
            double tf = 2.0 * M * N * K / (ms / REPS * 1e-3) / 1e12;
            char id[40]; algo_id(algo, id, sizeof(id));
            timed++;
            if(i == 0) deflt = tf;
            if(tf > best){ best = tf; besti = i; snprintf(bestid, sizeof(bestid), "%s", id); }
            tops.push_back({tf, i, {0}});
            snprintf(tops.back().id, sizeof(tops.back().id), "%s", id);
        }
        std::sort(tops.begin(), tops.end(), [](const Top& a, const Top& b){ return a.tf > b.tf; });
        printf("RESULT M=%d N=%d timed=%d failed=%d defaultTF=%.2f bestTF=%.2f bestIdx=%d bestId=%s\n",
               M, N, timed, failed, deflt, best, besti, bestid);
        for(size_t t = 0; t < tops.size() && t < 3; t++)
            printf("TOP M=%d N=%d rank=%zu idx=%d TF=%.2f id=%s\n", M, N, t+1, tops[t].idx, tops[t].tf, tops[t].id);
        fflush(stdout);
        hipFree(dA); hipFree(dB); hipFree(dC); hipFree(dD);
        hipblasLtMatrixLayoutDestroy(A); hipblasLtMatrixLayoutDestroy(B);
        hipblasLtMatrixLayoutDestroy(C); hipblasLtMatrixLayoutDestroy(D);
        hipblasLtMatmulPreferenceDestroy(pref);
        hipblasLtMatmulDescDestroy(desc);
    }
    hipFree(dws);
    hipblasLtDestroy(h);
    printf("SCREEN_ALL_DONE\n");
    return 0;
}
'''

def run(cmd, timeout=300, cwd=WORK):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

def run_watched(cmd, logname, timeout_s, cwd=WORK):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    logpath = os.path.join(cwd, logname)
    rcpath = logpath + ".rc"
    if os.path.exists(rcpath):
        os.remove(rcpath)
    full = f"({cmd}) > {logpath} 2>&1; echo $? > {rcpath}"
    p = subprocess.Popen(full, shell=True, cwd=cwd, env=env)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if os.path.exists(rcpath):
            break
        time.sleep(45)
        tail = ""
        try:
            with open(logpath) as f:
                lines = f.read().splitlines()
            tail = lines[-1][:110] if lines else ""
        except Exception:
            pass
        print(f"HEARTBEAT {logname} elapsed={int(time.time()-t0)}s last: {tail}", flush=True)
    if not os.path.exists(rcpath):
        p.kill()
        return -99, "WATCHED TIMEOUT"
    with open(rcpath) as f:
        rc = int(f.read().strip())
    with open(logpath) as f:
        content = f.read()
    return rc, content

with open(os.path.join(WORK, "screen.cpp"), "w") as f:
    f.write(CPP)
rc, out = run("hipcc -O2 -o screen1201 screen.cpp -I/opt/rocm/include -L/opt/rocm/lib -lhipblaslt -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | tail -15", 600)
print(out, flush=True)
if not os.path.exists(os.path.join(WORK, "screen1201")):
    print("SCREEN_COMPILE_FAILED", flush=True)
    raise SystemExit(10)
print("COMPILED", flush=True)
rc, out = run_watched("./screen1201", "screen-full.log", 6900)
print(out[-3000:], flush=True)
print("screen rc:", rc, flush=True)
print("DONE_SCREEN_FULL", flush=True)
