// top5pick.cpp - AnyChip #46 follow-through (Dec 31, 2026).
// Standalone top-5 candidate timer/selector for hipBLASLt on the RX 9070 XT.
//
// Finding (wave4-46-results.md): timing only the first 5 candidates the
// hipBLASLt heuristic returns for a shape, and keeping the measured best,
// recovers the true best (within 5%) on 44/47 panel shapes. This tool is that
// rule as a usable program: for each shape it
//   (1) calls hipblasLtMatmulAlgoGetHeuristic requesting >= 5 solutions,
//   (2) times the heuristic pick (rank 0) and each of the top-N returned
//       candidates with the wave4_bench timing protocol (Prob::timeAlgo,
//       copied verbatim so numbers are comparable),
//   (3) correctness-checks BOTH the pick and the measured best against an
//       FP64 CPU reference over the stored inputs (house both-sides rule),
//   (4) prints one JSON line per shape: pick time, per-candidate times,
//       chosen candidate (rank + solution index), best-of-N time, ratio.
//
// Usage:
//   top5pick --file shapes.txt [--top 5] [--want 16]
//   top5pick fp16 NN 4 4 65536 [wsMB] [--top 5]
// Shape lines:  dtype layout M N K [wsMB]     (wsMB defaults to 32, the
// wave-4 panel's heuristic workspace allowance; '#' starts a comment)
// dtype: fp16 | bf16 | fp32 ; layout: NN | NT | TN | TT
// Env: run with TENSILE_AUTO_GSU_ALGO=1 (standing rule for 9070 grading
// runs); the tool also sets it if unset, before creating the handle.
// Device: the RX 9070 XT is selected BY NAME, never by assumed index.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <iostream>
#include <fstream>
#include <algorithm>

static uint16_t f2h(float f){ uint32_t x; memcpy(&x,&f,4); uint32_t s=(x>>16)&0x8000; int e=((x>>23)&0xff)-112; uint32_t m=x&0x7fffff;
 if(e<=0) return s; if(e>=31) return s|0x7c00; return s|(e<<10)|(m>>13); }
static uint16_t f2b(float f){ uint32_t x; memcpy(&x,&f,4); return x>>16; }

// ---- Prob: copied from wave4_bench.cpp (inputs, layouts, timing protocol) ----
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
 float decAt(const std::vector<unsigned char>& s, size_t i) const { const unsigned char* q=&s[i*esz];
  if(f32){ float v; memcpy(&v,q,4); return v; } uint16_t u; memcpy(&u,q,2);
  if(bf){ uint32_t x=(uint32_t)u<<16; float v; memcpy(&v,&x,4); return v; }
  uint32_t sg=(u&0x8000)<<16; int e=(u>>10)&0x1f; uint32_t mm=u&0x3ff; uint32_t x;
  if(e==0) x=sg; else if(e==31) x=sg|0x7f800000|(mm<<13); else x=sg|((e+112)<<23)|(mm<<13);
  float v; memcpy(&v,&x,4); return v; }
 float avalS(long m, long k) const { return decAt(sA, tn?(size_t)(k+m*K):(size_t)(m+k*M)); }
 float bvalS(long k, long n) const { return decAt(sB, nt?(size_t)(k*N+n):(size_t)(k+n*K)); }
 // Timing protocol: verbatim from wave4_bench.cpp Prob::timeAlgo.
 double timeAlgo(const hipblasLtMatmulAlgo_t* algo, void* ws, size_t wsSize, int /*iters*/, int /*rounds*/){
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

// FP64-reference check (wave4_bench refCheck, returning values instead of printing).
// Accumulates the STORED (encoded) inputs in FP64: pure accumulation error.
static bool refCheckVals(Prob& P, const hipblasLtMatmulAlgo_t* algo, void* ws, double* relL2, double* maxAbs){
 if(P.run(algo,ws,256ull<<20)||hipDeviceSynchronize()||
    hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)) return false;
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
 *relL2 = sr>0?std::sqrt(se/sr):0.0; *maxAbs = mx; return true;
}

struct Shape { std::string dt, lay; long M,N,K; long wsMB; };

int main(int argc, char** argv){
 setenv("TENSILE_AUTO_GSU_ALGO","1",0); // standing rule; job env also sets it
 int topN=5, want=16;
 std::vector<Shape> shapes;
 std::string file;
 std::vector<std::string> pos;
 for(int i=1;i<argc;i++){ std::string a=argv[i];
  if(a=="--file"&&i+1<argc) file=argv[++i];
  else if(a=="--top"&&i+1<argc) topN=atoi(argv[++i]);
  else if(a=="--want"&&i+1<argc) want=atoi(argv[++i]);
  else pos.push_back(a); }
 if(want<topN) want=topN;
 auto parseLine=[&](const std::string& ln)->bool{
  std::string s=ln.substr(0,ln.find('#'));
  char dt[16],lay[16]; long M,N,K,wsMB=32;
  int n=sscanf(s.c_str(),"%15s %15s %ld %ld %ld %ld",dt,lay,&M,&N,&K,&wsMB);
  if(n<5) return false;
  shapes.push_back({dt,lay,M,N,K,wsMB}); return true; };
 if(!file.empty()){ std::ifstream f(file); std::string ln;
  if(!f){ fprintf(stderr,"cannot open %s\n",file.c_str()); return 2; }
  while(std::getline(f,ln)) parseLine(ln); }
 else if(pos.size()>=5){ std::string ln; for(auto&p:pos){ ln+=p; ln+=" "; } parseLine(ln); }
 if(shapes.empty()){ fprintf(stderr,"usage: top5pick --file shapes.txt [--top 5] [--want 16]\n"
   "   or: top5pick <dtype> <layout> <M> <N> <K> [wsMB]\n"); return 2; }

 // Select the RX 9070 XT BY NAME.
 int ndev=0; hipGetDeviceCount(&ndev); int dev=-1; std::string devName;
 for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
  if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; devName=pr.name; break; } }
 if(dev<0){ fprintf(stderr,"RX 9070 XT not found by name among %d devices\n",ndev); return 3; }
 hipSetDevice(dev);
 printf("{\"mode\":\"top5pick_header\",\"device_index\":%d,\"device_name\":\"%s\",\"top\":%d,\"want\":%d}\n",
   dev,devName.c_str(),topN,want); fflush(stdout);

 hipblasLtHandle_t H;
 if(hipblasLtCreate(&H)){ fprintf(stderr,"hipblasLtCreate failed\n"); return 4; }
 const size_t MAXWS = 256ull<<20;
 void* ws=nullptr;
 if(hipMalloc(&ws,MAXWS)){ fprintf(stderr,"ws alloc failed\n"); return 5; }

 int si=0;
 for(auto& sh : shapes){
  si++;
  fprintf(stderr,"[top5pick %d/%zu] %s %s %ldx%ldx%ld ws=%ldMiB\n",si,shapes.size(),
    sh.dt.c_str(),sh.lay.c_str(),sh.M,sh.N,sh.K,sh.wsMB); fflush(stderr);
  Prob P; int rc=P.init(H,sh.dt,sh.lay,sh.M,sh.N,sh.K);
  if(rc){ printf("{\"mode\":\"top5pick\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"error\":\"init rc=%d\"}\n",
    sh.dt.c_str(),sh.lay.c_str(),sh.M,sh.N,sh.K,rc); fflush(stdout); continue; }
  std::vector<hipblasLtMatmulHeuristicResult_t> res(want); int nres=0;
  rc=P.heuristic((uint64_t)sh.wsMB<<20, want, res.data(), &nres);
  if(rc){ printf("{\"mode\":\"top5pick\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"error\":\"heuristic rc=%d\"}\n",
    sh.dt.c_str(),sh.lay.c_str(),sh.M,sh.N,sh.K,rc); fflush(stdout); continue; }
  struct C{int rank; int idx; double ms; size_t wsneed;};
  std::vector<C> cs;
  for(int i=0;i<nres && (int)cs.size()<topN;i++){
   if(res[i].state!=HIPBLAS_STATUS_SUCCESS) continue;
   int idx=hipblaslt_ext::getIndexFromAlgo(res[i].algo);
   double ms=-1;
   if(res[i].workspaceSize<=MAXWS) ms=P.timeAlgo(&res[i].algo,ws,MAXWS,0,0);
   cs.push_back({i,idx,ms,res[i].workspaceSize});
  }
  if(cs.empty()||cs[0].ms<=0){ printf("{\"mode\":\"top5pick\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"error\":\"no timeable candidate\",\"n_candidates\":%d}\n",
    sh.dt.c_str(),sh.lay.c_str(),sh.M,sh.N,sh.K,nres); fflush(stdout); continue; }
  const C* best=&cs[0]; for(auto&c:cs) if(c.ms>0&&c.ms<best->ms) best=&c;
  // Both-sides correctness: check the pick AND the chosen best vs FP64.
  auto findRes=[&](int rank)->const hipblasLtMatmulAlgo_t*{ return &res[rank].algo; };
  double pickRel=-1,pickMx=-1,bestRel=-1,bestMx=-1;
  bool pickOk=refCheckVals(P,findRes(cs[0].rank),ws,&pickRel,&pickMx);
  bool bestOk = best->rank==cs[0].rank ? pickOk : refCheckVals(P,findRes(best->rank),ws,&bestRel,&bestMx);
  if(best->rank==cs[0].rank){ bestRel=pickRel; bestMx=pickMx; }
  const double REL_OK=0.01; // bf16 ~0.002, fp16 ~2e-4, fp32 ~1e-7 on this panel's inputs
  printf("{\"mode\":\"top5pick\",\"dtype\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"ws_mb\":%ld,"
         "\"n_candidates\":%d,\"n_timed\":%zu,"
         "\"pick_rank\":0,\"pick_index\":%d,\"pick_ms\":%.6f,"
         "\"chosen_rank\":%d,\"chosen_index\":%d,\"best_ms\":%.6f,\"ratio\":%.4f,"
         "\"pick_rel_l2\":%.6g,\"pick_max_abs_err\":%.6g,\"pick_correct\":%s,"
         "\"chosen_rel_l2\":%.6g,\"chosen_max_abs_err\":%.6g,\"chosen_correct\":%s,"
         "\"candidates\":[",
    sh.dt.c_str(),sh.lay.c_str(),sh.M,sh.N,sh.K,sh.wsMB,nres,cs.size(),
    cs[0].idx,cs[0].ms,best->rank,best->idx,best->ms, best->ms>0?cs[0].ms/best->ms:-1,
    pickRel,pickMx,(pickOk&&pickRel>=0&&pickRel<REL_OK)?"true":"false",
    bestRel,bestMx,(bestOk&&bestRel>=0&&bestRel<REL_OK)?"true":"false");
  for(size_t i=0;i<cs.size();i++) printf("%s{\"rank\":%d,\"index\":%d,\"ms\":%.6f,\"workspace\":%zu}",
    i?",":"",cs[i].rank,cs[i].idx,cs[i].ms,cs[i].wsneed);
  printf("]}\n"); fflush(stdout);
 }
 hipFree(ws);
 hipblasLtDestroy(H);
 return 0;
}
