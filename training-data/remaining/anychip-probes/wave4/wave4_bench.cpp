// wave2_bench_v2.cpp - wave-2 verification harness + wave-3 modes (Dec 31, 2026).
// Adds over wave2_bench_v: TT layout, input-class error modes for #44
//   35w wide dynamic range (sign x 10^U(-6,2)), 35d denormal-heavy (|x| < 2^-13),
//   35f floored random (|x| in [0.01,1], zero-mean, no denormals),
// and mode bp for #45 (batch-pick recording, layout-only, no buffers):
//   bp dtype layout M N K B   heuristic pick at 32 MiB ws for batch count B
// Copy of wave2_bench.cpp plus three modes aimed at killing the wave-2 claims:
//   chk dtype layout M N K idx   run ONE named solution index, FP64-reference check
//   tm  dtype layout M N K wsMB  time the heuristic pick made under a ws allowance
//   35r dtype layout M N K       error vs FP64 reference with RANDOM (non-dyadic) inputs
// chk/35r references accumulate the STORED (encoded) input values in FP64, so the
// number is pure accumulation error; for the dyadic inputs stored == original.
// Original modes 34/37/36/35 are unchanged.
// One hipBLASLt library per process (chosen by the runner via LD_LIBRARY_PATH /
// HIPBLASLT_TENSILE_LIBPATH). Reads mode lines on stdin, prints one JSON line each:
//   34 dtype layout M N K cand iters     worst-pick: time picker choice + heuristic candidates
//   37 dtype layout M N K                workspace flip: heuristic pick at 0/4/32/256 MiB
//   36 dtype layout M N K runs           determinism: identical-input repeats, bit-compare
//   35 dtype layout M N K                error vs true FP64 CPU reference (rel-L2, max-abs)
// Inputs are the same deterministic small values as bench.cpp (multiples of 1/16).
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <set>
#include <thread>
#include <iostream>
#include <algorithm>
#define CK(x) do{auto e=(x); if(e){printf("{\"error\":\"%s=%d\"}\n",#x,(int)e); fflush(stdout); return 1;}}while(0)
static uint16_t f2h(float f){ uint32_t x; memcpy(&x,&f,4); uint32_t s=(x>>16)&0x8000; int e=((x>>23)&0xff)-112; uint32_t m=x&0x7fffff;
 if(e<=0) return s; if(e>=31) return s|0x7c00; return s|(e<<10)|(m>>13); }
static uint16_t f2b(float f){ uint32_t x; memcpy(&x,&f,4); return x>>16; }
static uint64_t algoHash(const hipblasLtMatmulAlgo_t& a){ uint64_t h=1469598103934665603ull;
 const unsigned char* p=(const unsigned char*)&a; for(size_t i=0;i<sizeof(a);i++){ h^=p[i]; h*=1099511628211ull; } return h; }

struct Prob {
 hipblasLtHandle_t H;
 std::string dt, lay; long M,N,K;
 bool bf=false, f32=false, tn=false, nt=false; size_t esz=2;
 long aR=0,aC=0,bR=0,bC=0; size_t aPer=0,bPer=0,dPer=0;
 std::vector<float> hA,hB;
 std::vector<unsigned char> sA,sB,sD;
 void *dA=nullptr,*dB=nullptr,*dD=nullptr;
 hipblasLtMatmulDesc_t op=nullptr;
 hipblasLtMatrixLayout_t la=nullptr,lb=nullptr,lc=nullptr;
 float alpha=1.f, beta=0.f;
 hipDataType T=HIP_R_16F;
 int init(hipblasLtHandle_t h, const std::string& d, const std::string& l, long m, long n, long k){
  H=h; dt=d; lay=l; M=m; N=n; K=k;
  bf = dt=="bf16"; f32 = dt=="fp32"; tn = lay=="TN"||lay=="TT"; nt = lay=="NT"||lay=="TT";
  esz = f32?4:2; T = f32?HIP_R_32F:(bf?HIP_R_16BF:HIP_R_16F);
  aR=tn?K:M; aC=tn?M:K; bR=nt?N:K; bC=nt?K:N;
  aPer=(size_t)aR*aC; bPer=(size_t)bR*bC; dPer=(size_t)M*N;
  hA.resize(aPer); hB.resize(bPer);
  for(size_t i=0;i<aPer;i++) hA[i]=((int)((i*2654435761u>>13)%17)-8)*0.0625f;
  for(size_t i=0;i<bPer;i++) hB[i]=((int)((i*40503u>>7)%13)-6)*0.0625f;
  sA.assign(aPer*esz,0); sB.assign(bPer*esz,0); sD.assign(dPer*esz,0);
  auto put=[&](std::vector<unsigned char>& s, const std::vector<float>& hv, size_t per){
   for(size_t i=0;i<per;i++){ float v=hv[i]; unsigned char* p=&s[i*esz];
     if(f32) memcpy(p,&v,4); else { uint16_t u=bf?f2b(v):f2h(v); memcpy(p,&u,2); } } };
  put(sA,hA,aPer); put(sB,hB,bPer);
  if(hipMalloc(&dA,sA.size())||hipMalloc(&dB,sB.size())||hipMalloc(&dD,sD.size())) return 2;
  if(hipMemcpy(dA,sA.data(),sA.size(),hipMemcpyHostToDevice)||
     hipMemcpy(dB,sB.data(),sB.size(),hipMemcpyHostToDevice)) return 3;
  if(hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F)) return 4;
  hipblasOperation_t oa=tn?HIPBLAS_OP_T:HIPBLAS_OP_N, ob=nt?HIPBLAS_OP_T:HIPBLAS_OP_N;
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&oa,sizeof(oa));
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&ob,sizeof(ob));
  if(hipblasLtMatrixLayoutCreate(&la,T,aR,aC,aR)||hipblasLtMatrixLayoutCreate(&lb,T,bR,bC,bR)||
     hipblasLtMatrixLayoutCreate(&lc,T,M,N,M)) return 5;
  return 0;
 }
 ~Prob(){ if(dA)hipFree(dA); if(dB)hipFree(dB); if(dD)hipFree(dD);
  if(la)hipblasLtMatrixLayoutDestroy(la); if(lb)hipblasLtMatrixLayoutDestroy(lb); if(lc)hipblasLtMatrixLayoutDestroy(lc);
  if(op)hipblasLtMatmulDescDestroy(op); }
 int heuristic(uint64_t wsBytes, int want, hipblasLtMatmulHeuristicResult_t* res, int* nres){
  hipblasLtMatmulPreference_t pref; if(hipblasLtMatmulPreferenceCreate(&pref)) return 10;
  hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsBytes,sizeof(wsBytes));
  auto st=hipblasLtMatmulAlgoGetHeuristic(H,op,la,lb,lc,lc,pref,want,res,nres);
  hipblasLtMatmulPreferenceDestroy(pref);
  return (st||!*nres)?(int)st+100:0;
 }
 hipblasStatus_t run(const hipblasLtMatmulAlgo_t* algo, void* ws, size_t wsSize){
  return hipblasLtMatmul(H,op,&alpha,dA,la,dB,lb,&beta,dD,lc,dD,lc,algo,ws,wsSize,0);
 }
 float getD(long m, long n) const { const unsigned char* q=&sD[(m+n*M)*esz];
  if(f32){ float v; memcpy(&v,q,4); return v; } uint16_t u; memcpy(&u,q,2);
  if(bf){ uint32_t x=(uint32_t)u<<16; float v; memcpy(&v,&x,4); return v; }
  uint32_t s=(u&0x8000)<<16; int e=(u>>10)&0x1f; uint32_t mm=u&0x3ff; uint32_t x;
  if(e==0) x=s; else if(e==31) x=s|0x7f800000|(mm<<13); else x=s|((e+112)<<23)|(mm<<13);
  float v; memcpy(&v,&x,4); return v; }
 float aval(long m, long k) const { return tn?hA[k+m*K]:hA[m+k*M]; }
 float bval(long k, long n) const { return nt?hB[k*N+n]:hB[k+n*K]; }
 float decAt(const std::vector<unsigned char>& s, size_t i) const { const unsigned char* q=&s[i*esz];
  if(f32){ float v; memcpy(&v,q,4); return v; } uint16_t u; memcpy(&u,q,2);
  if(bf){ uint32_t x=(uint32_t)u<<16; float v; memcpy(&v,&x,4); return v; }
  uint32_t sg=(u&0x8000)<<16; int e=(u>>10)&0x1f; uint32_t mm=u&0x3ff; uint32_t x;
  if(e==0) x=sg; else if(e==31) x=sg|0x7f800000|(mm<<13); else x=sg|((e+112)<<23)|(mm<<13);
  float v; memcpy(&v,&x,4); return v; }
 float avalS(long m, long k) const { return decAt(sA, tn?(size_t)(k+m*K):(size_t)(m+k*M)); }
 float bvalS(long k, long n) const { return decAt(sB, nt?(size_t)(k*N+n):(size_t)(k+n*K)); }
 void randomize(uint32_t seed){ fillClass(seed, 0); }
 void fillClass(uint32_t seed, int cls){ uint32_t s=seed?seed:0x9e3779b9u;
  auto nxt=[&](){ s^=s<<13; s^=s>>17; s^=s<<5; return s; };
  auto uni=[&](){ return (nxt()>>8)*(1.0/16777216.0); };   // [0,1)
  auto gen=[&](){ float u=uni();
   if(cls==1){ float mag=powf(10.0f, u*8.0f-6.0f); return (nxt()&1)?mag:-mag; }        // wide: 1e-6..1e2
   if(cls==2){ return (float)((u*2.0-1.0)*0.0001220703125); }                          // denorm: |x|<2^-13
   if(cls==3){ float mag=0.01f+0.99f*u; return (nxt()&1)?mag:-mag; }                   // floored, zero-mean
   return (float)((nxt()>>8)*(1.0/8388608.0))*2.0f-1.0f; };                           // cls 0: v35r fill, uniform [-1,3)
  for(auto&v:hA) v=gen();
  for(auto&v:hB) v=gen();
  auto put=[&](std::vector<unsigned char>& sv, const std::vector<float>& hv, size_t per){
   for(size_t i=0;i<per;i++){ float v=hv[i]; unsigned char* p=&sv[i*esz];
     if(f32) memcpy(p,&v,4); else { uint16_t u=bf?f2b(v):f2h(v); memcpy(p,&u,2); } } };
  put(sA,hA,aPer); put(sB,hB,bPer);
  hipMemcpy(dA,sA.data(),sA.size(),hipMemcpyHostToDevice);
  hipMemcpy(dB,sB.data(),sB.size(),hipMemcpyHostToDevice); }
 double timeAlgo(const hipblasLtMatmulAlgo_t* algo, void* ws, size_t wsSize, int /*iters*/, int /*rounds*/){
  // Adaptive: measure one call, then pick an iteration count so each round
  // stays ~10-100 ms even for pathological fallback kernels.
  if(run(algo,ws,wsSize)) return -1; if(hipDeviceSynchronize()) return -1;
  for(int i=0;i<2;i++) run(algo,ws,wsSize); if(hipDeviceSynchronize()) return -1;
  hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
  hipEventRecord(a); run(algo,ws,wsSize); hipEventRecord(b);
  if(hipDeviceSynchronize()) return -1;
  float t1; hipEventElapsedTime(&t1,a,b); hipEventDestroy(a); hipEventDestroy(b);
  int iters = t1<0.5?50 : t1<5?10 : t1<50?3 : 1;
  std::vector<double> ms;
  for(int r=0;r<3;r++){ hipEventCreate(&a); hipEventCreate(&b);
   hipEventRecord(a); for(int i=0;i<iters;i++) run(algo,ws,wsSize); hipEventRecord(b);
   if(hipDeviceSynchronize()) return -1;
   float t; hipEventElapsedTime(&t,a,b); ms.push_back(t/iters); hipEventDestroy(a); hipEventDestroy(b); }
  std::sort(ms.begin(),ms.end()); return ms[1];
 }
};

// Run one algo, compare against FP64 accumulation of the STORED inputs.
static void refCheck(Prob& P, const hipblasLtMatmulAlgo_t* algo, void* ws, const char* modeName, long idxWanted){
 if(P.run(algo,ws,256ull<<20)||hipDeviceSynchronize()||
    hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)){
  printf("{\"mode\":\"%s\",\"error\":\"run/copy failed\"}\n",modeName); fflush(stdout); return; }
 const unsigned nthreads=8;
 std::vector<double> pSE(nthreads,0),pSR(nthreads,0),pMX(nthreads,0);
 std::vector<std::thread> pool;
 for(unsigned t=0;t<nthreads;t++){ size_t lo=P.dPer*t/nthreads, hi=P.dPer*(t+1)/nthreads;
  pool.emplace_back([&,t,lo,hi]{ double se=0,sr=0,mx=0;
   for(size_t o=lo;o<hi;o++){ long m=o%P.M, nn=o/P.M; double acc=0;
    for(long k=0;k<P.K;k++) acc+=(double)P.avalS(m,k)*(double)P.bvalS(k,nn);
    double got=P.getD(m,nn); double e=std::abs(got-acc); se+=e*e; sr+=acc*acc; if(e>mx)mx=e; }
   pSE[t]=se; pSR[t]=sr; pMX[t]=mx; });
 }
 for(auto&th:pool) th.join();
 double se=0,sr=0,mx=0; for(unsigned t=0;t<nthreads;t++){ se+=pSE[t]; sr+=pSR[t]; mx=std::max(mx,pMX[t]); }
 printf("{\"mode\":\"%s\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"idx\":%ld,"
        "\"rel_l2\":%.6g,\"max_abs_err\":%.6g,\"ref_l2\":%.6g}\n",
   modeName,P.dt.c_str(),P.lay.c_str(),P.M,P.N,P.K,idxWanted, sr>0?std::sqrt(se/sr):0.0, mx, std::sqrt(sr));
 fflush(stdout);
}



// ---- #19 fused-epilogue support ----
__global__ void epiKernel(const unsigned char* in, unsigned char* out, const float* bias,
                          long M, long N, int kind, int isF32, int isBF){
 // kind: 1=bias, 2=bias+gelu(tanh approx), 3=bias+relu ; D stored column-major (ld=M)
 long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
 long tot = M * N;
 if(i >= tot) return;
 long n = i / M;
 float v;
 if(isF32){ float x; memcpy(&x, in + (size_t)i * 4, 4); v = x; }
 else { uint16_t u; memcpy(&u, in + (size_t)i * 2, 2);
   if(isBF){ uint32_t x = (uint32_t)u << 16; memcpy(&v, &x, 4); }
   else { uint32_t s = (u & 0x8000) << 16; int e = (u >> 10) & 0x1f; uint32_t mm = u & 0x3ff; uint32_t x;
     if(e == 0) x = s; else if(e == 31) x = s | 0x7f800000 | (mm << 13); else x = s | ((e + 112) << 23) | (mm << 13);
     memcpy(&v, &x, 4); } }
 v += bias[n];
 if(kind == 2){ float x = v; v = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }
 if(kind == 3){ v = v > 0 ? v : 0.0f; }
 if(isF32){ memcpy(out + (size_t)i * 4, &v, 4); }
 else if(isBF){ uint32_t x; memcpy(&x, &v, 4); uint16_t u = (uint16_t)(x >> 16); memcpy(out + (size_t)i * 2, &u, 2); }
 else { uint32_t x; memcpy(&x, &v, 4); uint32_t s = (x >> 16) & 0x8000; int e = ((x >> 23) & 0xff) - 112; uint32_t mm = x & 0x7fffff;
   uint16_t u; if(e <= 0) u = s; else if(e >= 31) u = s | 0x7c00; else u = s | (e << 10) | (mm >> 13);
   memcpy(out + (size_t)i * 2, &u, 2); }
}

// ---- wave-4 additions ----
static int findAlgoIdx(Prob& P, long idxW, hipblasLtMatmulAlgo_t* out, size_t* wsNeed){
 const uint64_t wss[3]={32ull<<20, 0ull, 256ull<<20};
 for(int w=0;w<3;w++){
  std::vector<hipblasLtMatmulHeuristicResult_t> res(64); int nres=0;
  int rc=P.heuristic(wss[w],64,res.data(),&nres);
  if(rc) continue;
  for(int i=0;i<nres;i++){ if(res[i].state==HIPBLAS_STATUS_SUCCESS &&
    hipblaslt_ext::getIndexFromAlgo(res[i].algo)==(int)idxW){ *out=res[i].algo; if(wsNeed)*wsNeed=res[i].workspaceSize; return 0; } }
 }
 return -1;
}
static double timeRaw(hipblasLtHandle_t H, hipblasLtMatmulDesc_t op, const float* al,
  const void* dA, hipblasLtMatrixLayout_t la, const void* dB, hipblasLtMatrixLayout_t lb,
  const float* be, void* dD, hipblasLtMatrixLayout_t lc,
  const hipblasLtMatmulAlgo_t* algo, void* ws, size_t wsSize){
 auto run1=[&](){ return hipblasLtMatmul(H,op,al,dA,la,dB,lb,be,dD,lc,dD,lc,algo,ws,wsSize,0); };
 if(run1()) return -1; if(hipDeviceSynchronize()) return -1;
 for(int i=0;i<2;i++) run1(); if(hipDeviceSynchronize()) return -1;
 hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
 hipEventRecord(a); run1(); hipEventRecord(b); if(hipDeviceSynchronize()) return -1;
 float t1; hipEventElapsedTime(&t1,a,b); hipEventDestroy(a); hipEventDestroy(b);
 int iters = t1<0.5?50 : t1<5?10 : t1<50?3 : 1;
 std::vector<double> ms;
 for(int r=0;r<3;r++){ hipEventCreate(&a); hipEventCreate(&b);
  hipEventRecord(a); for(int i=0;i<iters;i++) run1(); hipEventRecord(b);
  if(hipDeviceSynchronize()) return -1;
  float t; hipEventElapsedTime(&t,a,b); ms.push_back(t/iters); hipEventDestroy(a); hipEventDestroy(b); }
 std::sort(ms.begin(),ms.end()); return ms[1];
}

int main(){
 hipblasLtHandle_t H; CK(hipblasLtCreate(&H));
 const size_t MAXWS = 256ull<<20;
 void* ws; CK(hipMalloc(&ws,MAXWS));
 std::string mode,dt,lay;
 while(std::cin>>mode){
  if(mode=="34"){
   int cand,iters; long M,N,K; std::cin>>dt>>lay>>M>>N>>K>>cand>>iters;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"34\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   std::vector<hipblasLtMatmulHeuristicResult_t> res(cand); int nres=0;
   rc=P.heuristic(32ull<<20,cand,res.data(),&nres);
   fprintf(stderr,"[34] %s %s %ldx%ldx%ld heuristic nres=%d rc=%d\n",dt.c_str(),lay.c_str(),M,N,K,nres,rc); fflush(stderr);
   if(rc){ printf("{\"mode\":\"34\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); continue; }
   struct C{int idx; uint64_t hash; double ms; double tf; size_t wsneed;};
   std::vector<C> cs; double flops=2.0*M*N*K;
   for(int i=0;i<nres;i++){
    if(res[i].state!=HIPBLAS_STATUS_SUCCESS) continue;
    int idx=hipblaslt_ext::getIndexFromAlgo(res[i].algo);
    fprintf(stderr,"[34] candidate %d index %d timing...\n",i,idx); fflush(stderr);
    double ms=-1;
    if(res[i].workspaceSize<=MAXWS) ms=P.timeAlgo(&res[i].algo,ws,MAXWS,iters,5);
    fprintf(stderr,"[34] candidate %d ms=%.4f\n",i,ms); fflush(stderr);
    cs.push_back({idx,algoHash(res[i].algo),ms, ms>0?flops/(ms*1e-3)/1e12:-1,res[i].workspaceSize});
   }
   if(cs.empty()||cs[0].ms<=0){ printf("{\"mode\":\"34\",\"error\":\"no timeable candidate\"}\n"); fflush(stdout); continue; }
   const C* best=&cs[0]; for(auto&c:cs) if(c.ms>0&&c.ms<best->ms) best=&c;
   printf("{\"mode\":\"34\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"n_candidates\":%d,"
          "\"pick_index\":%d,\"pick_hash\":\"%016lx\",\"pick_ms\":%.6f,\"pick_tflops\":%.3f,"
          "\"best_index\":%d,\"best_ms\":%.6f,\"best_tflops\":%.3f,\"ratio\":%.3f,\"candidates\":[",
     dt.c_str(),lay.c_str(),M,N,K,(int)cs.size(),cs[0].idx,(unsigned long)cs[0].hash,cs[0].ms,cs[0].tf,
     best->idx,best->ms,best->tf, best->tf/cs[0].tf);
   for(size_t i=0;i<cs.size();i++) printf("%s{\"index\":%d,\"ms\":%.6f,\"tflops\":%.3f,\"workspace\":%zu}",
     i?",":"",cs[i].idx,cs[i].ms,cs[i].tf,cs[i].wsneed);
   printf("]}\n"); fflush(stdout);
  } else if(mode=="37"){
   long M,N,K; std::cin>>dt>>lay>>M>>N>>K;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"37\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   const uint64_t sizes[4]={0,4ull<<20,32ull<<20,256ull<<20};
   // Compute everything first, print once: the library prints "autoGSU..."
   // noise to stdout during heuristic calls, which corrupts fragmented JSON.
   int firstIdx=0; bool flip=false; std::string out37;
   char buf[512];
   for(int i=0;i<4;i++){ hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
    int e=P.heuristic(sizes[i],1,r,&n); int idx=-1; uint64_t h=0; size_t wn=0;
    if(!e&&n){ idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo); h=algoHash(r[0].algo); wn=r[0].workspaceSize; }
    if(i==0) firstIdx=idx; else if(idx!=firstIdx) flip=true;
    snprintf(buf,sizeof(buf),"%s{\"workspace\":%llu,\"index\":%d,\"hash\":\"%016lx\",\"workspace_needed\":%zu}",
      i?",":"",(unsigned long long)sizes[i],idx,(unsigned long)h,wn);
    out37+=buf;
   }
   printf("{\"mode\":\"37\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"picks\":[%s],\"flip\":%s}\n",
     dt.c_str(),lay.c_str(),M,N,K,out37.c_str(),flip?"true":"false"); fflush(stdout);
  } else if(mode=="36"){
   long M,N,K,runs; std::cin>>dt>>lay>>M>>N>>K>>runs;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"36\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
   rc=P.heuristic(32ull<<20,1,r,&n);
   if(rc){ printf("{\"mode\":\"36\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); continue; }
   auto hashD=[&](){ uint64_t h=1469598103934665603ull; for(unsigned char c:P.sD){ h^=c; h*=1099511628211ull; } return h; };
   std::set<uint64_t> distinct; std::vector<unsigned char> ref; long diffs=0; bool ok=true;
   for(long i=0;i<runs;i++){
    if(P.run(&r[0].algo,ws,MAXWS)||hipDeviceSynchronize()){ ok=false; break; }
    if(hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)){ ok=false; break; }
    distinct.insert(hashD());
    if(i==0) ref=P.sD; else if(P.sD!=ref) diffs++;
   }
   int idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo);
   printf("{\"mode\":\"36\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"runs\":%ld,"
          "\"pick_index\":%d,\"diff_from_first\":%ld,\"distinct_patterns\":%zu,\"ok\":%s}\n",
     dt.c_str(),lay.c_str(),M,N,K,runs,idx,diffs,distinct.size(),ok?"true":"false");
   fflush(stdout);
  } else if(mode=="35"){
   long M,N,K; std::cin>>dt>>lay>>M>>N>>K;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"35\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
   rc=P.heuristic(32ull<<20,1,r,&n);
   if(rc){ printf("{\"mode\":\"35\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); continue; }
   if(P.run(&r[0].algo,ws,MAXWS)||hipDeviceSynchronize()||
      hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)){
    printf("{\"mode\":\"35\",\"error\":\"run/copy failed\"}\n"); fflush(stdout); continue; }
   std::vector<double> errs(P.dPer,0.0);
   unsigned nthreads=8; std::vector<std::thread> pool;
   auto worker=[&](size_t lo, size_t hi){ double se=0,sr=0,mx=0;
    for(size_t o=lo;o<hi;o++){ long m=o%P.M, nn=o/P.M; double acc=0;
     for(long k=0;k<P.K;k++) acc+=(double)P.aval(m,k)*(double)P.bval(k,nn);
     double got=P.getD(m,nn); double e=std::abs(got-acc); se+=e*e; sr+=acc*acc; mx=std::max(mx,e); errs[o]=0; }
    errs[lo]=se; if(lo+1<P.dPer) errs[lo+1]=sr; };
   // simpler: per-thread partials in separate arrays
   std::vector<double> pSE(nthreads,0),pSR(nthreads,0),pMX(nthreads,0);
   pool.clear();
   for(unsigned t=0;t<nthreads;t++){ size_t lo=P.dPer*t/nthreads, hi=P.dPer*(t+1)/nthreads;
    pool.emplace_back([&,t,lo,hi]{ double se=0,sr=0,mx=0;
     for(size_t o=lo;o<hi;o++){ long m=o%P.M, nn=o/P.M; double acc=0;
      for(long k=0;k<P.K;k++) acc+=(double)P.aval(m,k)*(double)P.bval(k,nn);
      double got=P.getD(m,nn); double e=std::abs(got-acc); se+=e*e; sr+=acc*acc; if(e>mx)mx=e; }
     pSE[t]=se; pSR[t]=sr; pMX[t]=mx; });
   }
   for(auto&th:pool) th.join();
   double se=0,sr=0,mx=0; for(unsigned t=0;t<nthreads;t++){ se+=pSE[t]; sr+=pSR[t]; mx=std::max(mx,pMX[t]); }
   int idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo);
   printf("{\"mode\":\"35\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"pick_index\":%d,"
          "\"rel_l2\":%.6g,\"max_abs_err\":%.6g,\"ref_l2\":%.6g}\n",
     dt.c_str(),lay.c_str(),M,N,K,idx, sr>0?std::sqrt(se/sr):0.0, mx, std::sqrt(sr));
   fflush(stdout);
  } else if(mode=="chk"){
   long M,N,K,idxW; std::cin>>dt>>lay>>M>>N>>K>>idxW;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"chk\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   std::vector<hipblasLtMatmulHeuristicResult_t> res(64); int nres=0;
   rc=P.heuristic(32ull<<20,64,res.data(),&nres);
   if(rc){ printf("{\"mode\":\"chk\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); continue; }
   int found=-1;
   for(int i=0;i<nres;i++){ if(res[i].state==HIPBLAS_STATUS_SUCCESS &&
     hipblaslt_ext::getIndexFromAlgo(res[i].algo)==(int)idxW){ found=i; break; } }
   if(found<0){ printf("{\"mode\":\"chk\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,"
     "\"idx\":%ld,\"found\":false,\"n_candidates\":%d}\n",dt.c_str(),lay.c_str(),M,N,K,idxW,nres); fflush(stdout); continue; }
   refCheck(P,&res[found].algo,ws,"chk",idxW);
  } else if(mode=="tm"){
   long M,N,K,wsMB; std::cin>>dt>>lay>>M>>N>>K>>wsMB;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"tm\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
   rc=P.heuristic((uint64_t)wsMB<<20,1,r,&n);
   if(rc||!n){ printf("{\"mode\":\"tm\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); continue; }
   double ms=-1;
   if(r[0].workspaceSize<=MAXWS) ms=P.timeAlgo(&r[0].algo,ws,MAXWS,0,0);
   int idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo);
   printf("{\"mode\":\"tm\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"ws_mb\":%ld,"
          "\"index\":%d,\"hash\":\"%016lx\",\"ms\":%.6f,\"workspace_needed\":%zu}\n",
     dt.c_str(),lay.c_str(),M,N,K,wsMB,idx,(unsigned long)algoHash(r[0].algo),ms,r[0].workspaceSize);
   fflush(stdout);
  } else if(mode=="35r"){
   long M,N,K; std::cin>>dt>>lay>>M>>N>>K;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"35r\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   P.randomize(20261231u);
   hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
   rc=P.heuristic(32ull<<20,1,r,&n);
   if(rc){ printf("{\"mode\":\"35r\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); continue; }
   int idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo);
   refCheck(P,&r[0].algo,ws,"35r",idx);
  } else if(mode=="35w"||mode=="35d"||mode=="35f"){
   long M,N,K; std::cin>>dt>>lay>>M>>N>>K;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"%s\",\"error\":\"init rc=%d\"}\n",mode.c_str(),rc); fflush(stdout); continue; }
   int cls = mode=="35w"?1:(mode=="35d"?2:3);
   P.fillClass(20261231u, cls);
   hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
   rc=P.heuristic(32ull<<20,1,r,&n);
   if(rc){ printf("{\"mode\":\"%s\",\"error\":\"heuristic rc=%d\"}\n",mode.c_str(),rc); fflush(stdout); continue; }
   int idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo);
   refCheck(P,&r[0].algo,ws,mode.c_str(),idx);
  } else if(mode=="bp"){
   long M,N,K,B; std::cin>>dt>>lay>>M>>N>>K>>B;
   bool bf=dt=="bf16", f32=dt=="fp32";
   hipDataType T=f32?HIP_R_32F:(bf?HIP_R_16BF:HIP_R_16F);
   bool tn=lay=="TN"||lay=="TT", nt=lay=="NT"||lay=="TT";
   long aR=tn?K:M, aC=tn?M:K, bR=nt?N:K, bC=nt?K:N;
   hipblasLtMatmulDesc_t op=nullptr; hipblasLtMatrixLayout_t la=nullptr,lb=nullptr,lc=nullptr;
   int rc=0;
   if(hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F)) rc=4;
   hipblasOperation_t oa=tn?HIPBLAS_OP_T:HIPBLAS_OP_N, ob=nt?HIPBLAS_OP_T:HIPBLAS_OP_N;
   hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&oa,sizeof(oa));
   hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&ob,sizeof(ob));
   if(!rc&&(hipblasLtMatrixLayoutCreate(&la,T,aR,aC,aR)||hipblasLtMatrixLayoutCreate(&lb,T,bR,bC,bR)||
      hipblasLtMatrixLayoutCreate(&lc,T,M,N,M))) rc=5;
   if(!rc&&B>1){ int64_t bc=B, sa=(int64_t)aR*aC, sb=(int64_t)bR*bC, sd=(int64_t)M*N;
    hipblasLtMatrixLayoutSetAttribute(la,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(la,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sa,sizeof(sa));
    hipblasLtMatrixLayoutSetAttribute(lb,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(lb,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sb,sizeof(sb));
    hipblasLtMatrixLayoutSetAttribute(lc,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(lc,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sd,sizeof(sd)); }
   hipblasLtMatmulHeuristicResult_t r[1]; int n=0; int hr=-999;
   if(!rc){ hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    uint64_t w=32ull<<20; hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&w,sizeof(w));
    hr=(int)hipblasLtMatmulAlgoGetHeuristic(H,op,la,lb,lc,lc,pref,1,r,&n);
    hipblasLtMatmulPreferenceDestroy(pref); }
   if(rc||hr||!n){ printf("{\"mode\":\"bp\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B\":%ld,\"error\":\"rc=%d hr=%d n=%d\"}\n",
     dt.c_str(),lay.c_str(),M,N,K,B,rc,hr,n); fflush(stdout); }
   else { int idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo);
    printf("{\"mode\":\"bp\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B\":%ld,\"index\":%d,\"hash\":\"%016lx\",\"workspace_needed\":%zu}\n",
     dt.c_str(),lay.c_str(),M,N,K,B,idx,(unsigned long)algoHash(r[0].algo),r[0].workspaceSize); fflush(stdout); }
   if(la)hipblasLtMatrixLayoutDestroy(la); if(lb)hipblasLtMatrixLayoutDestroy(lb); if(lc)hipblasLtMatrixLayoutDestroy(lc);
   if(op)hipblasLtMatmulDescDestroy(op);
  } else if(mode=="tmi"){
   long M,N,K,idxW; std::cin>>dt>>lay>>M>>N>>K>>idxW;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"tmi\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   hipblasLtMatmulAlgo_t algo; size_t wn=0;
   int f=findAlgoIdx(P,idxW,&algo,&wn);
   if(f){ printf("{\"mode\":\"tmi\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"idx\":%ld,\"found\":false}\n",
     dt.c_str(),lay.c_str(),M,N,K,idxW); fflush(stdout); continue; }
   double ms=-1; if(wn<=MAXWS) ms=P.timeAlgo(&algo,ws,MAXWS,0,0);
   printf("{\"mode\":\"tmi\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"idx\":%ld,\"found\":true,"
          "\"hash\":\"%016lx\",\"ms\":%.6f,\"workspace_needed\":%zu}\n",
     dt.c_str(),lay.c_str(),M,N,K,idxW,(unsigned long)algoHash(algo),ms,wn); fflush(stdout);
  } else if(mode=="cmp"){
   long M,N,K,iA,iB; std::cin>>dt>>lay>>M>>N>>K>>iA>>iB;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"cmp\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   hipblasLtMatmulAlgo_t aA,aB; size_t wA=0,wB=0;
   int fA=findAlgoIdx(P,iA,&aA,&wA), fB=findAlgoIdx(P,iB,&aB,&wB);
   if(fA||fB){ printf("{\"mode\":\"cmp\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"idx_a\":%ld,\"idx_b\":%ld,\"found_a\":%s,\"found_b\":%s}\n",
     dt.c_str(),lay.c_str(),M,N,K,iA,iB,fA?"false":"true",fB?"false":"true"); fflush(stdout); continue; }
   if(P.run(&aA,ws,MAXWS)||hipDeviceSynchronize()||hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)){
    printf("{\"mode\":\"cmp\",\"error\":\"run A failed\"}\n"); fflush(stdout); continue; }
   std::vector<unsigned char> bufA=P.sD;
   if(P.run(&aB,ws,MAXWS)||hipDeviceSynchronize()||hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)){
    printf("{\"mode\":\"cmp\",\"error\":\"run B failed\"}\n"); fflush(stdout); continue; }
   long ndiff=0; double maxd=0;
   for(size_t o=0;o<P.dPer;o++){ float va=P.decAt(bufA,o), vb=P.decAt(P.sD,o);
    if(memcmp(&bufA[o*P.esz],&P.sD[o*P.esz],P.esz)!=0) ndiff++;
    double d=std::abs((double)va-(double)vb); if(d>maxd)maxd=d; }
   printf("{\"mode\":\"cmp\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"idx_a\":%ld,\"idx_b\":%ld,"
          "\"n_diff\":%ld,\"n_elem\":%zu,\"max_abs_diff\":%.6g,\"bit_identical\":%s}\n",
     dt.c_str(),lay.c_str(),M,N,K,iA,iB,ndiff,P.dPer,maxd,ndiff==0?"true":"false"); fflush(stdout);
   refCheck(P,&aA,ws,"cmpA",iA);
   refCheck(P,&aB,ws,"cmpB",iB);
  } else if(mode=="cmpr"){
   long M,N,K,iA,iB; std::cin>>dt>>lay>>M>>N>>K>>iA>>iB;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"cmpr\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   P.randomize(20261231u);
   hipblasLtMatmulAlgo_t aA,aB; size_t wA=0,wB=0;
   int fA=findAlgoIdx(P,iA,&aA,&wA), fB=findAlgoIdx(P,iB,&aB,&wB);
   if(fA||fB){ printf("{\"mode\":\"cmpr\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"idx_a\":%ld,\"idx_b\":%ld,\"found_a\":%s,\"found_b\":%s}\n",
     dt.c_str(),lay.c_str(),M,N,K,iA,iB,fA?"false":"true",fB?"false":"true"); fflush(stdout); continue; }
   if(P.run(&aA,ws,MAXWS)||hipDeviceSynchronize()||hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)){
    printf("{\"mode\":\"cmpr\",\"error\":\"run A failed\"}\n"); fflush(stdout); continue; }
   std::vector<unsigned char> bufA=P.sD;
   if(P.run(&aB,ws,MAXWS)||hipDeviceSynchronize()||hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)){
    printf("{\"mode\":\"cmpr\",\"error\":\"run B failed\"}\n"); fflush(stdout); continue; }
   long ndiff=0; double maxd=0;
   for(size_t o=0;o<P.dPer;o++){ float va=P.decAt(bufA,o), vb=P.decAt(P.sD,o);
    if(memcmp(&bufA[o*P.esz],&P.sD[o*P.esz],P.esz)!=0) ndiff++;
    double d=std::abs((double)va-(double)vb); if(d>maxd)maxd=d; }
   printf("{\"mode\":\"cmpr\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"idx_a\":%ld,\"idx_b\":%ld,"
          "\"n_diff\":%ld,\"n_elem\":%zu,\"max_abs_diff\":%.6g,\"bit_identical\":%s}\n",
     dt.c_str(),lay.c_str(),M,N,K,iA,iB,ndiff,P.dPer,maxd,ndiff==0?"true":"false"); fflush(stdout);
   refCheck(P,&aA,ws,"cmprA",iA);
   refCheck(P,&aB,ws,"cmprB",iB);
  } else if(mode=="epi"){
   long M,N,K; int kind; std::cin>>dt>>lay>>M>>N>>K>>kind;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"epi\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   // bias vector (length N), small deterministic values
   std::vector<float> hBias(N); for(long i=0;i<N;i++) hBias[i]=((int)((i*40503u>>7)%13)-6)*0.0625f;
   void* dBias=nullptr; hipMalloc(&dBias, N*sizeof(float));
   hipMemcpy(dBias, hBias.data(), N*sizeof(float), hipMemcpyHostToDevice);
   // fused path: separate desc with epilogue
   hipblasLtMatmulDesc_t opF=nullptr; hipblasLtMatmulDescCreate(&opF,HIPBLAS_COMPUTE_32F,HIP_R_32F);
   hipblasOperation_t oa=P.tn?HIPBLAS_OP_T:HIPBLAS_OP_N, ob=P.nt?HIPBLAS_OP_T:HIPBLAS_OP_N;
   hipblasLtMatmulDescSetAttribute(opF,HIPBLASLT_MATMUL_DESC_TRANSA,&oa,sizeof(oa));
   hipblasLtMatmulDescSetAttribute(opF,HIPBLASLT_MATMUL_DESC_TRANSB,&ob,sizeof(ob));
   hipblasLtEpilogue_t ep = kind==1?HIPBLASLT_EPILOGUE_BIAS:(kind==2?HIPBLASLT_EPILOGUE_GELU_BIAS:HIPBLASLT_EPILOGUE_RELU_BIAS);
   hipblasLtMatmulDescSetAttribute(opF,HIPBLASLT_MATMUL_DESC_EPILOGUE,&ep,sizeof(ep));
   hipblasLtMatmulDescSetAttribute(opF,HIPBLASLT_MATMUL_DESC_BIAS_POINTER,&dBias,sizeof(dBias));
   hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
   uint64_t w32=32ull<<20; hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&w32,sizeof(w32));
   hipblasLtMatmulHeuristicResult_t rf[8]; int nf=0;
   auto stF=hipblasLtMatmulAlgoGetHeuristic(H,opF,P.la,P.lb,P.lc,P.lc,pref,8,rf,&nf);
   hipblasLtMatmulPreferenceDestroy(pref);
   double msF=-1; int idxF=-1;
   if(!stF&&nf){ idxF=hipblaslt_ext::getIndexFromAlgo(rf[0].algo);
    if(rf[0].workspaceSize<=MAXWS){
     auto runF=[&](){ return hipblasLtMatmul(H,opF,&P.alpha,P.dA,P.la,P.dB,P.lb,&P.beta,P.dD,P.lc,P.dD,P.lc,&rf[0].algo,ws,MAXWS,0); };
     if(!runF()){ hipDeviceSynchronize();
      for(int i=0;i<2;i++) runF(); hipDeviceSynchronize();
      hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
      hipEventRecord(a); for(int i=0;i<10;i++) runF(); hipEventRecord(b); hipDeviceSynchronize();
      float t; hipEventElapsedTime(&t,a,b); msF=t/10; hipEventDestroy(a); hipEventDestroy(b); }
    }
   }
   // snapshot fused output for a fused-vs-unfused sanity diff
   std::vector<unsigned char> fusedOut;
   if(msF>0){ hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost); fusedOut=P.sD; }
   // unfused path: plain pick + elementwise kernel in the same timing window
   hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
   rc=P.heuristic(32ull<<20,1,r,&n);
   double msU=-1; int idxU=-1;
   if(!rc&&n){ idxU=hipblaslt_ext::getIndexFromAlgo(r[0].algo);
    long tot=P.dPer; int threads=256; long blocks=(tot+threads-1)/threads;
    auto runU=[&](){ auto s=hipblasLtMatmul(H,P.op,&P.alpha,P.dA,P.la,P.dB,P.lb,&P.beta,P.dD,P.lc,P.dD,P.lc,&r[0].algo,ws,MAXWS,0);
     if(s) return s;
     hipLaunchKernelGGL(epiKernel, dim3((unsigned)blocks), dim3(threads), 0, 0,
       (const unsigned char*)P.dD, (unsigned char*)P.dD, (const float*)dBias, M, N, kind, P.f32?1:0, P.bf?1:0);
     return (hipblasStatus_t)hipGetLastError(); };
    if(!runU()){ hipDeviceSynchronize();
     for(int i=0;i<2;i++) runU(); hipDeviceSynchronize();
     hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
     hipEventRecord(a); for(int i=0;i<10;i++) runU(); hipEventRecord(b); hipDeviceSynchronize();
     float t; hipEventElapsedTime(&t,a,b); msU=t/10; hipEventDestroy(a); hipEventDestroy(b); }
   }
   double maxd=-1;
   if(msF>0&&msU>0){ hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost);
    maxd=0; for(size_t o=0;o<P.dPer;o++){ double d=std::abs((double)P.decAt(fusedOut,o)-(double)P.decAt(P.sD,o)); if(d>maxd)maxd=d; } }
   printf("{\"mode\":\"epi\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"kind\":%d,"
          "\"fused_idx\":%d,\"fused_ms\":%.6f,\"unfused_idx\":%d,\"unfused_ms\":%.6f,\"speedup\":%.3f,"
          "\"fused_vs_unfused_maxdiff\":%.6g,\"heurF_rc\":%d,\"heurF_n\":%d}\n",
     dt.c_str(),lay.c_str(),M,N,K,kind,idxF,msF,idxU,msU,(msF>0&&msU>0)?msU/msF:-1,maxd,(int)stF,nf);
   fflush(stdout);
   hipFree(dBias); hipblasLtMatmulDescDestroy(opF);
  } else if(mode=="h36"){
   long M,N,K; std::cin>>dt>>lay>>M>>N>>K;
   Prob P; int rc=P.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"h36\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
   rc=P.heuristic(32ull<<20,1,r,&n);
   if(rc){ printf("{\"mode\":\"h36\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); continue; }
   if(P.run(&r[0].algo,ws,MAXWS)||hipDeviceSynchronize()||hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)){
    printf("{\"mode\":\"h36\",\"error\":\"run failed\"}\n"); fflush(stdout); continue; }
   uint64_t h=1469598103934665603ull; for(unsigned char c:P.sD){ h^=c; h*=1099511628211ull; }
   int idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo);
   printf("{\"mode\":\"h36\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"pick_index\":%d,\"out_hash\":\"%016lx\"}\n",
     dt.c_str(),lay.c_str(),M,N,K,idx,(unsigned long)h); fflush(stdout);
  } else if(mode=="36c"){
   long M,N,K,runs; std::cin>>dt>>lay>>M>>N>>K>>runs;
   Prob P1,P2; int rc=P1.init(H,dt,lay,M,N,K); if(!rc) rc=P2.init(H,dt,lay,M,N,K);
   if(rc){ printf("{\"mode\":\"36c\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); continue; }
   hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
   rc=P1.heuristic(32ull<<20,1,r,&n);
   if(rc){ printf("{\"mode\":\"36c\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); continue; }
   if(P1.run(&r[0].algo,ws,MAXWS)||hipDeviceSynchronize()||hipMemcpy(P1.sD.data(),P1.dD,P1.sD.size(),hipMemcpyDeviceToHost)){
    printf("{\"mode\":\"36c\",\"error\":\"solo run failed\"}\n"); fflush(stdout); continue; }
   std::vector<unsigned char> ref=P1.sD;
   hipStream_t s1,s2; hipStreamCreate(&s1); hipStreamCreate(&s2);
   long bad1=0,bad2=0,badX=0;
   for(long i=0;i<runs;i++){
    hipblasLtMatmul(H,P1.op,&P1.alpha,P1.dA,P1.la,P1.dB,P1.lb,&P1.beta,P1.dD,P1.lc,P1.dD,P1.lc,&r[0].algo,ws,MAXWS,s1);
    hipblasLtMatmul(H,P2.op,&P2.alpha,P2.dA,P2.la,P2.dB,P2.lb,&P2.beta,P2.dD,P2.lc,P2.dD,P2.lc,&r[0].algo,ws,MAXWS,s2);
    hipStreamSynchronize(s1); hipStreamSynchronize(s2);
    hipMemcpy(P1.sD.data(),P1.dD,P1.sD.size(),hipMemcpyDeviceToHost);
    hipMemcpy(P2.sD.data(),P2.dD,P2.sD.size(),hipMemcpyDeviceToHost);
    if(P1.sD!=ref) bad1++; if(P2.sD!=ref) bad2++; if(P1.sD!=P2.sD) badX++;
   }
   hipStreamDestroy(s1); hipStreamDestroy(s2);
   int idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo);
   printf("{\"mode\":\"36c\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"runs\":%ld,\"pick_index\":%d,"
          "\"stream1_diff_runs\":%ld,\"stream2_diff_runs\":%ld,\"cross_diff_runs\":%ld}\n",
     dt.c_str(),lay.c_str(),M,N,K,runs,idx,bad1,bad2,badX); fflush(stdout);
  } else if(mode=="34p"){
   long M,N,K,pad; std::cin>>dt>>lay>>M>>N>>K>>pad;
   bool bf=dt=="bf16", f32=dt=="fp32"; size_t esz=f32?4:2;
   hipDataType T=f32?HIP_R_32F:(bf?HIP_R_16BF:HIP_R_16F);
   bool tn=lay=="TN"||lay=="TT", nt=lay=="NT"||lay=="TT";
   long aR=tn?K:M, aC=tn?M:K, bR=nt?N:K, bC=nt?K:N;
   size_t aN=(size_t)aC*(aR+pad), bN=(size_t)bC*(bR+pad), dN=(size_t)N*(M+pad);
   std::vector<unsigned char> sA(aN*esz), sB(bN*esz);
   for(size_t i=0;i<aN;i++){ float v=((int)((i*2654435761u>>13)%17)-8)*0.0625f; unsigned char*p=&sA[i*esz];
     if(f32)memcpy(p,&v,4); else { uint16_t u=bf?f2b(v):f2h(v); memcpy(p,&u,2);} }
   for(size_t i=0;i<bN;i++){ float v=((int)((i*40503u>>7)%13)-6)*0.0625f; unsigned char*p=&sB[i*esz];
     if(f32)memcpy(p,&v,4); else { uint16_t u=bf?f2b(v):f2h(v); memcpy(p,&u,2);} }
   void *dA=nullptr,*dB=nullptr,*dD=nullptr;
   hipMalloc(&dA,aN*esz); hipMalloc(&dB,bN*esz); hipMalloc(&dD,dN*esz);
   hipMemcpy(dA,sA.data(),aN*esz,hipMemcpyHostToDevice); hipMemcpy(dB,sB.data(),bN*esz,hipMemcpyHostToDevice);
   hipblasLtMatmulDesc_t op=nullptr; hipblasLtMatrixLayout_t la=nullptr,lb=nullptr,lc=nullptr;
   hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F);
   hipblasOperation_t oa=tn?HIPBLAS_OP_T:HIPBLAS_OP_N, ob=nt?HIPBLAS_OP_T:HIPBLAS_OP_N;
   hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&oa,sizeof(oa));
   hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&ob,sizeof(ob));
   hipblasLtMatrixLayoutCreate(&la,T,aR,aC,aR+pad); hipblasLtMatrixLayoutCreate(&lb,T,bR,bC,bR+pad);
   hipblasLtMatrixLayoutCreate(&lc,T,M,N,M+pad);
   hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
   uint64_t w32=32ull<<20; hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&w32,sizeof(w32));
   std::vector<hipblasLtMatmulHeuristicResult_t> res(8); int nres=0;
   auto st=hipblasLtMatmulAlgoGetHeuristic(H,op,la,lb,lc,lc,pref,8,res.data(),&nres);
   hipblasLtMatmulPreferenceDestroy(pref);
   float al=1.f, be=0.f;
   if(st||!nres){ printf("{\"mode\":\"34p\",\"error\":\"heuristic st=%d n=%d\"}\n",(int)st,nres); fflush(stdout); }
   else {
    struct C{int idx; double ms;}; std::vector<C> cs;
    for(int i=0;i<nres;i++){ if(res[i].state!=HIPBLAS_STATUS_SUCCESS) continue;
     double ms=-1; if(res[i].workspaceSize<=MAXWS) ms=timeRaw(H,op,&al,dA,la,dB,lb,&be,dD,lc,&res[i].algo,ws,MAXWS);
     cs.push_back({hipblaslt_ext::getIndexFromAlgo(res[i].algo),ms}); }
    const C* best=&cs[0]; for(auto&c:cs) if(c.ms>0&&c.ms<best->ms) best=&c;
    printf("{\"mode\":\"34p\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"pad\":%ld,"
           "\"pick_index\":%d,\"pick_ms\":%.6f,\"best_index\":%d,\"best_ms\":%.6f,\"ratio\":%.3f,\"candidates\":[",
      dt.c_str(),lay.c_str(),M,N,K,pad,cs[0].idx,cs[0].ms,best->idx,best->ms,
      (best->ms>0&&cs[0].ms>0)?cs[0].ms/best->ms:-1);
    for(size_t i=0;i<cs.size();i++) printf("%s{\"index\":%d,\"ms\":%.6f}",i?",":"",cs[i].idx,cs[i].ms);
    printf("]}\n"); fflush(stdout);
   }
   hipFree(dA); hipFree(dB); hipFree(dD);
   hipblasLtMatrixLayoutDestroy(la); hipblasLtMatrixLayoutDestroy(lb); hipblasLtMatrixLayoutDestroy(lc);
   hipblasLtMatmulDescDestroy(op);
  } else if(mode=="bcmp"){
   long M,N,K,B1,B2; std::cin>>dt>>lay>>M>>N>>K>>B1>>B2;
   // fp32 NN only (the #38 tiny shape family)
   auto buildB=[&](long B, hipblasLtMatmulDesc_t& op, hipblasLtMatrixLayout_t& la,
                   hipblasLtMatrixLayout_t& lb, hipblasLtMatrixLayout_t& lc){
    hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F);
    hipblasOperation_t on=HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&on,sizeof(on));
    hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&on,sizeof(on));
    hipblasLtMatrixLayoutCreate(&la,HIP_R_32F,M,K,M);
    hipblasLtMatrixLayoutCreate(&lb,HIP_R_32F,K,N,K);
    hipblasLtMatrixLayoutCreate(&lc,HIP_R_32F,M,N,M);
    int64_t bc=B, sa=(int64_t)M*K, sb=(int64_t)K*N, sd=(int64_t)M*N;
    hipblasLtMatrixLayoutSetAttribute(la,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(la,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sa,sizeof(sa));
    hipblasLtMatrixLayoutSetAttribute(lb,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(lb,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sb,sizeof(sb));
    hipblasLtMatrixLayoutSetAttribute(lc,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(lc,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sd,sizeof(sd));
   };
   auto pickFor=[&](hipblasLtMatmulDesc_t op, hipblasLtMatrixLayout_t la, hipblasLtMatrixLayout_t lb,
                    hipblasLtMatrixLayout_t lc, hipblasLtMatmulAlgo_t* algo, int* idx){
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    uint64_t w=32ull<<20; hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&w,sizeof(w));
    hipblasLtMatmulHeuristicResult_t r[1]; int n=0;
    auto st=hipblasLtMatmulAlgoGetHeuristic(H,op,la,lb,lc,lc,pref,1,r,&n);
    hipblasLtMatmulPreferenceDestroy(pref);
    if(st||!n) return -1; *algo=r[0].algo; *idx=hipblaslt_ext::getIndexFromAlgo(r[0].algo); return 0;
   };
   long Bmax=std::max(B1,B2);
   size_t aN=(size_t)Bmax*M*K, bN=(size_t)Bmax*K*N, dN=(size_t)Bmax*M*N;
   std::vector<float> hA(aN), hB(bN);
   for(size_t i=0;i<aN;i++) hA[i]=((int)(((i%(M*K))*2654435761u>>13)%17)-8)*0.0625f;
   for(size_t i=0;i<bN;i++) hB[i]=((int)(((i%(K*N))*40503u>>7)%13)-6)*0.0625f;
   void *dA=nullptr,*dB=nullptr,*dD=nullptr;
   hipMalloc(&dA,aN*4); hipMalloc(&dB,bN*4); hipMalloc(&dD,dN*4);
   hipMemcpy(dA,hA.data(),aN*4,hipMemcpyHostToDevice); hipMemcpy(dB,hB.data(),bN*4,hipMemcpyHostToDevice);
   float al=1.f, be=0.f;
   auto runB=[&](long B, std::vector<float>& out, int* idxOut){
    hipblasLtMatmulDesc_t op; hipblasLtMatrixLayout_t la,lb,lc;
    buildB(B,op,la,lb,lc);
    hipblasLtMatmulAlgo_t algo; int idx=-1;
    int rc=pickFor(op,la,lb,lc,&algo,&idx);
    if(!rc){ hipblasLtMatmul(H,op,&al,dA,la,dB,lb,&be,dD,lc,dD,lc,&algo,ws,MAXWS,0); hipDeviceSynchronize();
     out.assign((size_t)B*M*N,0); hipMemcpy(out.data(),dD,(size_t)B*M*N*4,hipMemcpyDeviceToHost); }
    *idxOut=idx;
    hipblasLtMatrixLayoutDestroy(la); hipblasLtMatrixLayoutDestroy(lb); hipblasLtMatrixLayoutDestroy(lc);
    hipblasLtMatmulDescDestroy(op);
    return rc;
   };
   std::vector<float> o1,o2; int i1=-1,i2=-1;
   int r1=runB(B1,o1,&i1), r2=runB(B2,o2,&i2);
   if(r1||r2){ printf("{\"mode\":\"bcmp\",\"error\":\"run rc=%d/%d\"}\n",r1,r2); fflush(stdout); }
   else { long Bm=std::min(B1,B2); size_t ncmp=(size_t)Bm*M*N; long nd=0; double md=0;
    for(size_t i=0;i<ncmp;i++){ if(memcmp(&o1[i],&o2[i],4)!=0) nd++; double d=std::abs((double)o1[i]-(double)o2[i]); if(d>md)md=d; }
    printf("{\"mode\":\"bcmp\",\"dtype\":\"fp32\",\"layout\":\"NN\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B1\":%ld,\"B2\":%ld,"
           "\"pick_B1\":%d,\"pick_B2\":%d,\"n_diff\":%ld,\"n_elem\":%zu,\"max_abs_diff\":%.6g,\"bit_identical\":%s}\n",
      M,N,K,B1,B2,i1,i2,nd,ncmp,md,nd==0?"true":"false"); fflush(stdout); }
   hipFree(dA); hipFree(dB); hipFree(dD);
  } else {
   std::string rest; std::getline(std::cin,rest);
   printf("{\"error\":\"unknown mode %s\"}\n",mode.c_str()); fflush(stdout);
  }
 }
 return 0;
}
