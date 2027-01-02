#!/usr/bin/env python3
"""Survey B10b: rewrite proof_tn.cpp CLEAN (all env controls baked in, grade
truly skippable), verify build + per-run cost, verify table steering with an
in-file index, then sweep all solution indices of the TN home file at
1024x2048x2048 (progress prints every 10, incremental JSON, 55-min budget)."""
import json, os, subprocess, time
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
FNAME = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat"
STOCK = "/opt/rocm/lib/hipblaslt/library"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
CPP = r"""
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define CK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("ERR hipblaslt %d at line %d\n",(int)s,__LINE__); return 2; } }while(0)
#define HK(x) do{ auto s=(x); if(s!=hipSuccess){ printf("ERR hip %d at line %d\n",(int)s,__LINE__); return 2; } }while(0)
static float rnd(uint32_t &s){ s = s*1664525u + 1013904223u; return ((s>>9) & 0xFFFF) / 32768.0f - 1.0f; }
int main(int argc, char** argv){
    int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    hipblasLtHandle_t h; CK(hipblasLtCreate(&h));
    hipblasLtMatmulDesc_t desc; CK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    hipblasLtMatrixLayout_t lA, lB, lD;
    CK(hipblasLtMatrixLayoutCreate(&lA, HIP_R_16F, K, M, K));
    CK(hipblasLtMatrixLayoutCreate(&lB, HIP_R_16F, K, N, K));
    CK(hipblasLtMatrixLayoutCreate(&lD, HIP_R_16F, M, N, M));
    std::vector<__half> hA((size_t)K*M), hB((size_t)K*N);
    std::vector<double> Alog, Blog;
    uint32_t s = 12345;
    bool skipGrade = getenv("PT_SKIP_GRADE") != nullptr;
    if (!skipGrade) { Alog.resize((size_t)M*K); Blog.resize((size_t)K*N); }
    for (size_t i=0;i<(size_t)K*M;i++){ float v = rnd(s); hA[i] = __float2half(v); if (!skipGrade) Alog[i] = v; }
    // hB stored (K x N) col-major: element (k,n) at n*K+k; logical Blog[k*N+n]
    for (int n=0;n<N;n++) for (int k=0;k<K;k++){ float v = rnd(s); hB[(size_t)n*K+k] = __float2half(v); if (!skipGrade) Blog[(size_t)k*N+n] = v; }
    if (!skipGrade) { // rebuild Alog consistently with hA fill order: Alog was filled in same sequence as hA (m*K+k order = storage order m*K+k) -> consistent
    }
    void *dA,*dB,*dD; HK(hipMalloc(&dA, hA.size()*2)); HK(hipMalloc(&dB, hB.size()*2)); HK(hipMalloc(&dD, (size_t)M*N*2));
    HK(hipMemcpy(dA, hA.data(), hA.size()*2, hipMemcpyHostToDevice));
    HK(hipMemcpy(dB, hB.data(), hB.size()*2, hipMemcpyHostToDevice));
    hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
    size_t maxws = (size_t)512*1024*1024;
    CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxws, sizeof(maxws)));
    hipblasLtMatmulHeuristicResult_t res[16]; int cnt = 0;
    CK(hipblasLtMatmulAlgoGetHeuristic(h, desc, lA, lB, lD, lD, pref, 16, res, &cnt));
    printf("HEURISTIC count=%d\n", cnt);
    for (int i=0;i<cnt;i++){ uint32_t ix; memcpy(&ix, &res[i].algo, 4); printf("HEUR %d index=%u ws=%zu\n", i, ix, res[i].workspaceSize); }
    int fj = getenv("PT_FORCE_IDX") ? atoi(getenv("PT_FORCE_IDX")) : 0;
    hipblasLtMatmulAlgo_t algo = res[fj].algo;
    unsigned char* ab = (unsigned char*)&algo;
    char idhex[33]; for (int i=0;i<16;i++) sprintf(idhex+2*i, "%02x", ab[i]); idhex[32]=0;
    uint32_t solidx; memcpy(&solidx, ab, 4);
    printf("DEFAULT id=%s index=%u ws=%zu\n", idhex, solidx, res[fj].workspaceSize);
    size_t wsbytes = res[fj].workspaceSize > 79691776 ? res[fj].workspaceSize : 79691776;
    void* ws; HK(hipMalloc(&ws, wsbytes));
    float alpha = 1.0f, beta = 0.0f;
    auto call = [&]() { return hipblasLtMatmul(h, desc, &alpha, dA, lA, dB, lB, &beta, dD, lD, dD, lD, &algo, ws, wsbytes, 0); };
    CK(call()); HK(hipDeviceSynchronize());
    if (!skipGrade) {
        std::vector<__half> hD((size_t)M*N);
        HK(hipMemcpy(hD.data(), dD, hD.size()*2, hipMemcpyDeviceToHost));
        double num=0, den=0;
        for (int n=0;n<N;n++) for (int m=0;m<M;m++){
            double ref=0; for (int k=0;k<K;k++) ref += Alog[(size_t)m*K+k]*Blog[(size_t)k*N+n];
            double got = __half2float(hD[(size_t)n*M+m]);
            num += (got-ref)*(got-ref); den += ref*ref;
        }
        printf("GRADE rel=%.3e\n", sqrt(num/den));
    }
    int iters = getenv("PT_ITERS") ? atoi(getenv("PT_ITERS")) : 50;
    int npass = getenv("PT_PASSES") ? atoi(getenv("PT_PASSES")) : 2;
    for (int pass=0; pass<npass; pass++){
        for (int i=0;i<10;i++) call();
        HK(hipDeviceSynchronize());
        hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
        hipEventRecord(e0);
        for (int i=0;i<iters;i++) call();
        hipEventRecord(e1); HK(hipDeviceSynchronize());
        float ms; hipEventElapsedTime(&ms, e0, e1);
        double tf = 2.0*M*N*K / (ms/iters) / 1e9;
        printf("PASS%d %.4f ms %.1f TF\n", pass, ms/iters, tf);
    }
    return 0;
}
"""
open(f"{D}/proof_tn.cpp", "w").write(CPP)
rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 proof_tn.cpp -o proof_tn -lhipblaslt 2>&1 | grep -E 'error' | head -6; test -x proof_tn && echo BUILD_OK")
out("== build"); out(o[-400:])
BASE = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
t0 = time.time()
rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=300, env=BASE)
out(f"== full-mode smoke rc={rc} ({time.time()-t0:.1f}s)"); out(o[-450:])
t0 = time.time()
env = dict(BASE); env.update({"PT_SKIP_GRADE": "1", "PT_ITERS": "25", "PT_PASSES": "1"})
rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=300, env=env)
out(f"== sweep-mode smoke rc={rc} ({time.time()-t0:.1f}s per run)"); out(o[-300:])
SWEEP = r'''
import msgpack, os, subprocess, json, time, sys
FNAME = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat"
STOCK = "/opt/rocm/lib/hipblaslt/library"
KEY = [1024, 2048, 1, 2048]
D = "~/survey/b"
with open(f"{STOCK}/{FNAME}", "rb") as f:
    data = msgpack.unpack(f, raw=False, strict_map_key=False)
tbl = data["library"]["rows"][1]["library"]["table"]
ids = [s.get("index") for s in data["solutions"] if isinstance(s, dict)]
side = f"{D}/side-sweep"
os.makedirs(side, exist_ok=True)
for f in os.listdir(STOCK):
    dst = os.path.join(side, f)
    if f == FNAME: continue
    if not os.path.exists(dst): os.symlink(os.path.join(STOCK, f), dst)
def set_entry(idx):
    hit = [e for e in tbl if e.get("key") == KEY]
    if hit:
        for e in hit: e["index"] = idx
    else:
        tbl.append({"key": KEY, "index": idx})
    with open(os.path.join(side, FNAME), "wb") as f:
        f.write(msgpack.packb(data, use_bin_type=True))
def proof_side():
    env = dict(os.environ); env.update({"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0",
        "PT_SKIP_GRADE": "1", "PT_ITERS": "25", "PT_PASSES": "1", "HIPBLASLT_TENSILE_LIBPATH": side})
    try:
        r = subprocess.run([f"{D}/proof_tn", "1024", "2048", "2048"], capture_output=True, text=True, timeout=300, env=env)
        o = r.stdout + r.stderr
    except Exception:
        return None, None
    idx = tf = None
    for line in o.splitlines():
        if line.startswith("DEFAULT"): idx = int(line.split("index=")[1].split()[0])
        if line.startswith("PASS0"): tf = float(line.split()[-2])
    return idx, tf
probe_id = next(i for i in ids if i != 86617)
set_entry(probe_id)
got, tf = proof_side()
print(f"STEER CHECK: set {probe_id} -> default became {got} tf={tf}", flush=True)
if got != probe_id:
    print("STEERING FAILED", flush=True); sys.exit(0)
heur = [86617, 86517, 86513, 86625, 86425, 86462, 86402, 86592, 86514, 86627, 86368, 86555, 86626, 86842, 86579, 86623]
referenced = {e.get("index") for e in tbl}
order = []
for i in heur + sorted(x for x in referenced if x is not None) + ids:
    if i not in order: order.append(i)
print(f"sweep order: {len(order)} candidates", flush=True)
results = {}
rpath = f"{D}/sweep-1024x2048x2048.json"
t0 = time.time()
BUDGET = 3300
for n, cand in enumerate(order):
    if time.time() - t0 > BUDGET:
        print(f"BUDGET STOP at {n}/{len(order)}", flush=True); break
    set_entry(cand)
    got, tf = proof_side()
    results[cand] = {"got": got, "tf": tf}
    if n % 10 == 0:
        json.dump(results, open(rpath, "w"))
        best = max(((v["tf"] or 0, k) for k, v in results.items()))
        print(f"[hb] sweep {n}/{len(order)} elapsed {time.time()-t0:.0f}s best={best[1]}@{best[0]:.1f}TF", flush=True)
json.dump(results, open(rpath, "w"))
ranked = sorted(((v["tf"] or 0, k) for k, v in results.items()), reverse=True)
print("TOP10:", [(k, round(t, 1)) for t, k in ranked[:10]], flush=True)
print("default 86617:", results.get(86617), flush=True)
print(f"SWEEP DONE {len(results)} candidates in {time.time()-t0:.0f}s", flush=True)
'''
open("/tmp/b10b_sweep.py", "w").write(SWEEP)
rc, o = run("python3 /tmp/b10b_sweep.py", timeout=6900)
out(o[-2600:])
out("B10B DONE")
