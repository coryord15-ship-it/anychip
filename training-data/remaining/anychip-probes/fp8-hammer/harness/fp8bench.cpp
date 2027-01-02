// fp8bench.cpp - FP8 Hammer harness (Dec 31, 2026).
// hipBLASLt FP8 (e4m3/e5m2) + BF16 measurement bench for the RX 9070 XT,
// built on the wave-4 top5pick/wave4_bench Prob/timeAlgo/refCheck protocol
// (timing protocol copied verbatim so numbers are comparable across waves).
//
// Modes (one JSON object per cell on stdout; progress lines interleave):
//   pick    <fmt> <layout> <M> <N> <K> [--fill F] [--top 8] [--want 16] [--ws MB]
//   census  <fmt> <layout> <M> <N> <K>
//   batch   <fmt> <layout> <M> <N> <K> <B> <full|bcast>
//   wsflip  <fmt> <layout> <M> <N> <K>
//   pickidx <fmt> <layout> <M> <N> <K> [warmup]
//   ldpad   <fmt> <layout> <M> <N> <K> <padA> <padB>
//   degen   <fmt> <layout> <case>     (one case per process; driver isolates)
//   splitk  <fmt> <M> <N> <K> <chunks> <fp32|fp16>   (NT only; chunks=1 = native)
// Batch driver form: fp8bench run <file>  -- each line: mode + args as above.
// fmt: e4m3 | e5m2 | bf16 ; layout: NN | NT | TN | TT
// fill: dyadic (house default) | rand | wide | denorm | floor
// FP8: per-tensor scalar scales (=1.0) via A/B_SCALE_POINTER; D = FP32,
// auto-fallback to BF16 when FP32-out is refused or the output is huge
// (recorded per cell). Correctness: FP64 reference over the STORED (encoded)
// inputs; full check when M*N*K <= 2e8, else sampled (<=4096 outputs,
// disclosed). Device selected BY NAME ("9070 XT"). TENSILE_AUTO_GSU_ALGO=1.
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
#include <sstream>
#include <algorithm>

// ---------------- FP8 codec (RNE, dedicated per format) ----------------
// e4m3: 1/4/3, bias 7, NO infinity; S.1111.111 = NaN; max normal 448
// (exp field 15, man 6). e5m2: 1/5/2, bias 15, with inf/nan (fp16-like).
static uint8_t f32_to_e4m3(float f){
 uint32_t x; memcpy(&x,&f,4);
 uint32_t sign=(x>>16)&0x80;
 if(std::isnan(f)) return (uint8_t)(sign|0x7f);
 double a=fabs((double)f);
 if(a==0.0) return (uint8_t)sign;
 if(a>=464.0) return (uint8_t)(sign|0x7e); // saturates to 448
 int e2; double fr=frexp(a,&e2); // a = fr * 2^e2, fr in [0.5,1)
 int E=e2-1;                      // unbiased exponent of the leading bit
 int field=E+7;
 if(field<=0){ // subnormal: quantum 2^-9
   double q=a*512.0; long long qi=(long long)floor(q); double rem=q-(double)qi;
   if(rem>0.5||(rem==0.5&&((qi&1)))) qi++;
   if(qi>=8) return (uint8_t)(sign|0x08); // rounds up to min normal
   return (uint8_t)(sign|(uint32_t)qi);
 }
 double frac=(fr*2.0)-1.0; // in [0,1)
 double md=frac*8.0; long long mi=(long long)floor(md); double rem=md-(double)mi;
 if(rem>0.5||(rem==0.5&&((mi&1)))) mi++;
 if(mi>=8){ mi=0; field++; }
 if(field>=15&&mi>=7) return (uint8_t)(sign|0x7e); // would hit NaN code; clamp 448
 if(field>15) return (uint8_t)(sign|0x7e);
 return (uint8_t)(sign|(field<<3)|(uint32_t)mi);
}
static float e4m3_to_f32(uint8_t v){
 if((v&0x7f)==0x7f) return NAN;
 int e=(v>>3)&0xf; uint32_t m=v&7;
 float val;
 if(e==0) val=ldexpf((float)m,-9);
 else val=ldexpf(1.0f+(float)m/8.0f, e-7);
 return (v&0x80)?-val:val;
}
static uint8_t f32_to_e5m2(float f){
 uint32_t x; memcpy(&x,&f,4);
 uint32_t sign=(x>>16)&0x80;
 int bexp=(int)((x>>23)&0xff);
 uint32_t man=x&0x7fffff;
 if(bexp==0xff) return (uint8_t)(sign|(31<<2)|(man?2:0)); // inf / nan
 int e=bexp-127+15;
 if(e>=31) return (uint8_t)(sign|(31<<2)); // overflow -> inf
 if(e<=0){
   if(e<-3) return (uint8_t)sign;
   uint32_t m=man|0x800000;
   int sh=(1-e)+(23-2);
   uint32_t kept=m>>sh, rem=m&((1u<<sh)-1), half=1u<<(sh-1);
   if(rem>half||(rem==half&&(kept&1))) kept++;
   return (uint8_t)(sign|kept);
 }
 uint32_t kept=man>>(23-2), rem=man&((1u<<(23-2))-1), half=1u<<(22-2);
 if(rem>half||(rem==half&&(kept&1))){ kept++; if(kept==4){ kept=0; e++; if(e>=31) return (uint8_t)(sign|(31<<2)); } }
 return (uint8_t)(sign|(e<<2)|kept);
}
static float e5m2_to_f32(uint8_t v){
 int e=(v>>2)&0x1f; uint32_t m=v&3;
 if(e==0){ float val=ldexpf((float)m,-16); return (v&0x80)?-val:val; }
 if(e==31){ if(m==0){ return (v&0x80)?-INFINITY:INFINITY; } return NAN; }
 float val=ldexpf(1.0f+(float)m/4.0f, e-15);
 return (v&0x80)?-val:val;
}
static uint16_t f2b(float f){ uint32_t x; memcpy(&x,&f,4); return (uint16_t)(x>>16); }
static float b2f(uint16_t u){ uint32_t x=(uint32_t)u<<16; float v; memcpy(&v,&x,4); return v; }

// deterministic LCG for fills/sampling
struct Lcg{ uint64_t s; Lcg(uint64_t seed):s(seed){}
 uint64_t next(){ s=s*6364136223846793005ULL+1442695040888963407ULL; return s>>11; }
 double uni(){ return (next()&0xffffff)/(double)0x1000000; } };

// ---------------- Prob ----------------
enum class DT { E4M3, E5M2, BF16 };
struct Prob {
 hipblasLtHandle_t H;
 DT dt; std::string lay; long M,N,K;
 bool tn=false, nt=false; size_t esz=1;
 long aR=0,aC=0,bR=0,bC=0; size_t aPer=0,bPer=0,dPer=0;
 long padA=0,padB=0; long aLd=0,bLd=0;
 std::vector<float> hA,hB;                 // float source values
 std::vector<unsigned char> sA,sB;         // stored (encoded) operands
 std::vector<unsigned char> sD;            // stored output (host copy)
 void *dA=nullptr,*dB=nullptr,*dD=nullptr,*dSA=nullptr,*dSB=nullptr;
 hipblasLtMatmulDesc_t op=nullptr;
 hipblasLtMatrixLayout_t la=nullptr,lb=nullptr,lc=nullptr;
 float alpha=1.f, beta=0.f;
 hipDataType T=HIP_R_8F_E4M3, DT_=HIP_R_32F; size_t dEsz=4; bool dIsF32=true;
 std::string fill="dyadic";
 float scaleA=1.f, scaleB=1.f;
 bool isFp8() const { return dt!=DT::BF16; }
 float encA(float v) const { return v; } // (unused; encoding done at store time)
 void storeVal(std::vector<unsigned char>& s, size_t i, float v){
   unsigned char* p=&s[i*esz];
   if(dt==DT::BF16){ uint16_t u=f2b(v); memcpy(p,&u,2); }
   else if(dt==DT::E4M3){ *p=f32_to_e4m3(v); }
   else { *p=f32_to_e5m2(v); }
 }
 float decStored(const std::vector<unsigned char>& s, size_t i) const {
   const unsigned char* p=&s[i*esz];
   if(dt==DT::BF16){ uint16_t u; memcpy(&u,p,2); return b2f(u); }
   if(dt==DT::E4M3) return e4m3_to_f32(*p);
   return e5m2_to_f32(*p);
 }
 float genVal(uint64_t i, bool isB){
   if(fill=="dyadic"){
     if(!isB) return ((int)((i*2654435761u>>13)%17)-8)*0.0625f;
     return ((int)((i*40503u>>7)%13)-6)*0.0625f;
   }
   Lcg g(0x9e3779b97f4a7c15ULL + i*0x2545F4914F6CDD1DULL + (isB?0x1234567ULL:0));
   double u=g.uni(), u2=g.uni();
   if(fill=="rand") return (float)(-1.0+4.0*u);
   if(fill=="wide"){ double mag=pow(10.0,-6.0+8.0*u); return (float)((u2<0.5?-1.0:1.0)*mag); }
   if(fill=="denorm"){ double mag=ldexp(0.25+0.75*u,-13); return (float)((u2<0.5?-1.0:1.0)*mag); }
   if(fill=="floor"){ double mag=0.01+0.99*u; return (float)((u2<0.5?-1.0:1.0)*mag); }
   return 0.f;
 }
 // init: padA/padB = extra leading-dimension rows (element units)
 int init(hipblasLtHandle_t h, DT d, const std::string& l, long m, long n, long k,
          long pa=0, long pb=0, const std::string& fl="dyadic"){
  H=h; dt=d; lay=l; M=m; N=n; K=k; padA=pa; padB=pb; fill=fl;
  tn = lay=="TN"||lay=="TT"; nt = lay=="NT"||lay=="TT";
  esz = isFp8()?1:2;
  T = dt==DT::E4M3?HIP_R_8F_E4M3:(dt==DT::E5M2?HIP_R_8F_E5M2:HIP_R_16BF);
  aR=tn?K:M; aC=tn?M:K; bR=nt?N:K; bC=nt?K:N;
  aLd=aR+padA; bLd=bR+padB;
  aPer=(size_t)aLd*aC; bPer=(size_t)bLd*bC; dPer=(size_t)M*N;
  size_t aBytes=(size_t)aR*aC*esz, bBytes=(size_t)bR*bC*esz;
  // VRAM guard (padded buffers allocated at logical size + pad rows)
  size_t aAlloc=(size_t)aPer*esz, bAlloc=(size_t)bPer*esz;
  dIsF32 = ((double)dPer*4.0 <= 3.0*1073741824.0);
  DT_ = dIsF32?HIP_R_32F:HIP_R_16BF; dEsz = dIsF32?4:2;
  if((double)aAlloc+bAlloc+(double)dPer*dEsz > 13.0*1073741824.0) return 9;
  hA.resize((size_t)aR*aC); hB.resize((size_t)bR*bC);
  for(size_t i=0;i<(size_t)aR*aC;i++) hA[i]=genVal(i,false);
  for(size_t i=0;i<(size_t)bR*bC;i++) hB[i]=genVal(i,true);
  sA.assign(aAlloc,0); sB.assign(bAlloc,0); sD.assign((size_t)dPer*dEsz,0);
  for(long c=0;c<aC;c++) for(long r=0;r<aR;r++) storeVal(sA,(size_t)c*aLd+r,hA[(size_t)c*aR+r]);
  for(long c=0;c<bC;c++) for(long r=0;r<bR;r++) storeVal(sB,(size_t)c*bLd+r,hB[(size_t)c*bR+r]);
  (void)aBytes; (void)bBytes;
  if(hipMalloc(&dA,sA.size())||hipMalloc(&dB,sB.size())||hipMalloc(&dD,sD.size())) return 2;
  if(hipMemcpy(dA,sA.data(),sA.size(),hipMemcpyHostToDevice)||
     hipMemcpy(dB,sB.data(),sB.size(),hipMemcpyHostToDevice)) return 3;
  if(hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F)) return 4;
  hipblasOperation_t oa=tn?HIPBLAS_OP_T:HIPBLAS_OP_N, ob=nt?HIPBLAS_OP_T:HIPBLAS_OP_N;
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&oa,sizeof(oa));
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&ob,sizeof(ob));
  if(isFp8()){
    if(hipMalloc(&dSA,4)||hipMalloc(&dSB,4)) return 6;
    hipMemcpy(dSA,&scaleA,4,hipMemcpyHostToDevice); hipMemcpy(dSB,&scaleB,4,hipMemcpyHostToDevice);
    void* pA=dSA; void* pB=dSB;
    auto s1=hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,&pA,sizeof(pA));
    auto s2=hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,&pB,sizeof(pB));
    if(s1||s2) return 7;
  }
  if(hipblasLtMatrixLayoutCreate(&la,T,aR,aC,aLd)||hipblasLtMatrixLayoutCreate(&lb,T,bR,bC,bLd)||
     hipblasLtMatrixLayoutCreate(&lc,DT_,M,N,M)) return 5;
  return 0;
 }
 ~Prob(){ if(dA)hipFree(dA); if(dB)hipFree(dB); if(dD)hipFree(dD); if(dSA)hipFree(dSA); if(dSB)hipFree(dSB);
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
 float getD(long m, long n) const { const unsigned char* q=&sD[(size_t)(m+n*M)*dEsz];
  if(dIsF32){ float v; memcpy(&v,q,4); return v; } uint16_t u; memcpy(&u,q,2); return b2f(u); }
 float avalS(long m, long k) const { long r=tn?k:m, c=tn?m:k; return decStored(sA,(size_t)c*aLd+r); }
 float bvalS(long k, long n) const { long r=nt?n:k, c=nt?k:n; return decStored(sB,(size_t)c*bLd+r); }
 // Timing protocol: verbatim from wave4_bench.cpp Prob::timeAlgo (via top5pick).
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

// FP64-reference check over stored inputs; full if M*N*K<=2e8 else sampled.
static bool refCheckVals(Prob& P, const hipblasLtMatmulAlgo_t* algo, void* ws,
                         double* relL2, double* maxAbs, long* nChecked, bool* sampled){
 if(P.run(algo,ws,256ull<<20)||hipDeviceSynchronize()||
    hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost)) return false;
 long total=(long)P.dPer;
 bool samp = ((double)P.M*(double)P.N*(double)P.K > 2.0e8) && total>4096;
 *sampled=samp;
 long want = samp ? (long)std::min<double>(4096, std::max(256.0, 2.0e8/std::max(1.0,(double)P.K))) : total;
 if(want>total) want=total;
 std::vector<long> idx;
 if(samp){ Lcg g(0x51ed270bULL); std::vector<char> seen(total,0);
   while((long)idx.size()<want){ long v=(long)(g.next()%(uint64_t)total); if(!seen[v]){ seen[v]=1; idx.push_back(v); } } }
 else { idx.resize(total); for(long i=0;i<total;i++) idx[i]=i; }
 const unsigned nthreads=8;
 std::vector<double> pSE(nthreads,0),pSR(nthreads,0),pMX(nthreads,0);
 std::vector<std::thread> pool;
 for(unsigned t=0;t<nthreads;t++){ size_t lo=idx.size()*t/nthreads, hi=idx.size()*(t+1)/nthreads;
  pool.emplace_back([&,t,lo,hi]{ double se=0,sr=0,mx=0;
   for(size_t j=lo;j<hi;j++){ long o=idx[j]; long m=o%P.M, nn=o/P.M; double acc=0;
    for(long k=0;k<P.K;k++) acc+=(double)P.avalS(m,k)*(double)P.bvalS(k,nn);
    double got=P.getD(m,nn); double e=std::abs(got-acc); se+=e*e; sr+=acc*acc; if(e>mx)mx=e; }
   pSE[t]=se; pSR[t]=sr; pMX[t]=mx; });
 }
 for(auto&th:pool) th.join();
 double se=0,sr=0,mx=0; for(unsigned t=0;t<nthreads;t++){ se+=pSE[t]; sr+=pSR[t]; mx=std::max(mx,pMX[t]); }
 *relL2 = sr>0?std::sqrt(se/sr):0.0; *maxAbs = mx; *nChecked=(long)idx.size(); return true;
}


// ---------------- shared helpers ----------------
static std::string fmtName(DT d){ return d==DT::E4M3?"e4m3":(d==DT::E5M2?"e5m2":"bf16"); }
static bool parseFmt(const std::string& s, DT& d){
 if(s=="e4m3"){ d=DT::E4M3; return true; } if(s=="e5m2"){ d=DT::E5M2; return true; }
 if(s=="bf16"){ d=DT::BF16; return true; } return false; }
static uint16_t f2h(float f){ uint32_t x; memcpy(&x,&f,4); uint32_t s=(x>>16)&0x8000; int e=((x>>23)&0xff)-112; uint32_t m=x&0x7fffff;
 if(e<=0) return (uint16_t)s; if(e>=31) return (uint16_t)(s|0x7c00); return (uint16_t)(s|(e<<10)|(m>>13)); }
static float h2f(uint16_t u){ uint32_t s=(u&0x8000)<<16; int e=(u>>10)&0x1f; uint32_t mm=u&0x3ff; uint32_t x;
 if(e==0) x=s; else if(e==31) x=s|0x7f800000|(mm<<13); else x=s|((e+112)<<23)|(mm<<13);
 float v; memcpy(&v,&x,4); return v; }

// Check P.sD (already filled) against the FP64 stored-input reference.
static void checkGivenD(Prob& P, double* relL2, double* maxAbs, long* nChecked, bool* sampled){
 long total=(long)P.dPer;
 bool samp = ((double)P.M*(double)P.N*(double)P.K > 2.0e8) && total>4096;
 *sampled=samp;
 long want = samp ? (long)std::min<double>(4096, std::max(256.0, 2.0e8/std::max(1.0,(double)P.K))) : total;
 if(want>total) want=total;
 std::vector<long> idx;
 if(samp){ Lcg g(0x51ed270bULL); std::vector<char> seen(total,0);
   while((long)idx.size()<want){ long v=(long)(g.next()%(uint64_t)total); if(!seen[v]){ seen[v]=1; idx.push_back(v); } } }
 else { idx.resize(total); for(long i=0;i<total;i++) idx[i]=i; }
 const unsigned nthreads=8;
 std::vector<double> pSE(nthreads,0),pSR(nthreads,0),pMX(nthreads,0);
 std::vector<std::thread> pool;
 for(unsigned t=0;t<nthreads;t++){ size_t lo=idx.size()*t/nthreads, hi=idx.size()*(t+1)/nthreads;
  pool.emplace_back([&,t,lo,hi]{ double se=0,sr=0,mx=0;
   for(size_t j=lo;j<hi;j++){ long o=idx[j]; long m=o%P.M, nn=o/P.M; double acc=0;
    for(long k=0;k<P.K;k++) acc+=(double)P.avalS(m,k)*(double)P.bvalS(k,nn);
    double got=P.getD(m,nn); double e=std::abs(got-acc); se+=e*e; sr+=acc*acc; if(e>mx)mx=e; }
   pSE[t]=se; pSR[t]=sr; pMX[t]=mx; });
 }
 for(auto&th:pool) th.join();
 double se=0,sr=0,mx=0; for(unsigned t=0;t<nthreads;t++){ se+=pSE[t]; sr+=pSR[t]; mx=std::max(mx,pMX[t]); }
 *relL2 = sr>0?std::sqrt(se/sr):0.0; *maxAbs = mx; *nChecked=(long)idx.size();
}

static hipblasLtHandle_t gH=nullptr;
static void* gWs=nullptr;
static const size_t MAXWS = 256ull<<20;

// ---------------- cell executors ----------------
struct PickOut {
 bool ok=false; std::string err; int nCand=0; int pickIdx=-1; double pickMs=-1;
 int bestRank=-1, bestIdx=-1; double bestMs=-1, ratio=-1;
 double pickRel=-1, pickMx=-1, bestRel=-1, bestMx=-1; long nChecked=0; bool sampled=false;
 std::vector<std::pair<int,double>> cand; // (index, ms) in rank order
};
static PickOut runPick(Prob& P, int topN, int want, uint64_t wsMB){
 PickOut o;
 std::vector<hipblasLtMatmulHeuristicResult_t> res(want); int nres=0;
 int rc=P.heuristic(wsMB<<20, want, res.data(), &nres);
 o.nCand=nres;
 if(rc){ o.err="heuristic rc="+std::to_string(rc); return o; }
 struct C{int rank; int idx; double ms;};
 std::vector<C> cs;
 for(int i=0;i<nres && (int)cs.size()<topN;i++){
   if(res[i].state!=HIPBLAS_STATUS_SUCCESS) continue;
   int idx=hipblaslt_ext::getIndexFromAlgo(res[i].algo);
   double ms=-1;
   if(res[i].workspaceSize<=MAXWS) ms=P.timeAlgo(&res[i].algo,gWs,MAXWS,0,0);
   cs.push_back({i,idx,ms});
 }
 if(cs.empty()||cs[0].ms<=0){ o.err="no timeable candidate"; return o; }
 const C* best=&cs[0]; for(auto&c:cs) if(c.ms>0&&c.ms<best->ms) best=&c;
 o.pickIdx=cs[0].idx; o.pickMs=cs[0].ms; o.bestRank=best->rank; o.bestIdx=best->idx; o.bestMs=best->ms;
 o.ratio = best->ms>0 ? cs[0].ms/best->ms : -1;
 for(auto&c:cs) o.cand.push_back({c.idx,c.ms});
 double r1,m1,r2,m2; long nc=0; bool sm=false;
 if(refCheckVals(P,&res[cs[0].rank].algo,gWs,&r1,&m1,&nc,&sm)){ o.pickRel=r1; o.pickMx=m1; o.nChecked=nc; o.sampled=sm; }
 if(best->rank!=cs[0].rank){ if(refCheckVals(P,&res[best->rank].algo,gWs,&r2,&m2,&nc,&sm)){ o.bestRel=r2; o.bestMx=m2; } }
 else { o.bestRel=o.pickRel; o.bestMx=o.pickMx; }
 o.ok=true; return o;
}
static void printPick(const char* mode, Prob& P, const PickOut& o, const std::string& extra=""){
 printf("{\"mode\":\"%s\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"fill\":\"%s\",\"dout\":\"%s\"",
   mode, fmtName(P.dt).c_str(), P.lay.c_str(), P.M, P.N, P.K, P.fill.c_str(), P.dIsF32?"f32":"bf16");
 if(!extra.empty()) printf(",%s", extra.c_str());
 if(!o.ok){ printf(",\"error\":\"%s\",\"n_candidates\":%d}\n", o.err.c_str(), o.nCand); fflush(stdout); return; }
 printf(",\"n_candidates\":%d,\"pick_index\":%d,\"pick_ms\":%.6f,\"best_rank\":%d,\"best_index\":%d,\"best_ms\":%.6f,\"ratio\":%.4f,"
        "\"pick_rel_l2\":%.6g,\"pick_max_abs_err\":%.6g,\"best_rel_l2\":%.6g,\"best_max_abs_err\":%.6g,"
        "\"n_checked\":%ld,\"sampled\":%s,\"candidates\":[",
   o.nCand,o.pickIdx,o.pickMs,o.bestRank,o.bestIdx,o.bestMs,o.ratio,o.pickRel,o.pickMx,o.bestRel,o.bestMx,
   o.nChecked,o.sampled?"true":"false");
 bool first=true; for(auto&pr:o.cand){ printf("%s[%d,%.6f]", first?"":",", pr.first, pr.second); first=false; }
 printf("]}\n"); fflush(stdout);
}

static int execPick(DT dt, const std::string& lay, long M, long N, long K,
                    const std::string& fill, int topN, int want, uint64_t wsMB,
                    long padA=0, long padB=0, const char* mode="pick", const std::string& extra=""){
 Prob P; int rc=P.init(gH,dt,lay,M,N,K,padA,padB,fill);
 if(rc){ printf("{\"mode\":\"%s\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"error\":\"init rc=%d\"}\n",
   mode, fmtName(dt).c_str(), lay.c_str(), M,N,K,rc); fflush(stdout); return 0; }
 PickOut o=runPick(P,topN,want,wsMB);
 printPick(mode,P,o,extra);
 return 0;
}

static int execCensus(DT dt, const std::string& lay, long M, long N, long K){
 Prob P; int rc=P.init(gH,dt,lay,M,N,K);
 if(rc){ printf("{\"mode\":\"census\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"error\":\"init rc=%d\"}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K,rc); fflush(stdout); return 0; }
 std::vector<hipblasLtMatmulHeuristicResult_t> res(16); int nres=0;
 rc=P.heuristic(32ull<<20, 16, res.data(), &nres);
 int firstIdx=-1; size_t firstWs=0; int runStatus=-999; int nSuccess=0;
 if(!rc && nres>0){
   for(int i=0;i<nres;i++) if(res[i].state==HIPBLAS_STATUS_SUCCESS) nSuccess++;
   firstIdx=hipblaslt_ext::getIndexFromAlgo(res[0].algo); firstWs=res[0].workspaceSize;
   if(res[0].workspaceSize<=MAXWS){ runStatus=(int)P.run(&res[0].algo,gWs,MAXWS); if(!runStatus) runStatus=(int)hipDeviceSynchronize(); }
 }
 printf("{\"mode\":\"census\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"dout\":\"%s\","
        "\"heuristic_rc\":%d,\"n_candidates\":%d,\"n_success\":%d,\"first_index\":%d,\"first_workspace\":%zu,\"first_run_status\":%d}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K, P.dIsF32?"f32":"bf16", rc, nres, nSuccess, firstIdx, firstWs, runStatus);
 fflush(stdout); return 0;
}

static int execWsflip(DT dt, const std::string& lay, long M, long N, long K){
 Prob P; int rc=P.init(gH,dt,lay,M,N,K);
 if(rc){ printf("{\"mode\":\"wsflip\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"error\":\"init rc=%d\"}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K,rc); fflush(stdout); return 0; }
 auto getPick=[&](uint64_t wsB, int* idx, double* ms)->int{
   std::vector<hipblasLtMatmulHeuristicResult_t> res(16); int nres=0;
   int r=P.heuristic(wsB,16,res.data(),&nres);
   if(r||nres<1) return r?r:101;
   *idx=hipblaslt_ext::getIndexFromAlgo(res[0].algo);
   *ms = res[0].workspaceSize<=MAXWS ? P.timeAlgo(&res[0].algo,gWs,MAXWS,0,0) : -1;
   return 0; };
 int i0=-1,i32=-1; double m0=-1,m32=-1;
 int r0=getPick(0,&i0,&m0), r32=getPick(32ull<<20,&i32,&m32);
 printf("{\"mode\":\"wsflip\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,"
        "\"rc_ws0\":%d,\"pick_ws0\":%d,\"ms_ws0\":%.6f,\"rc_ws32\":%d,\"pick_ws32\":%d,\"ms_ws32\":%.6f,\"flip\":%s}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K, r0,i0,m0, r32,i32,m32, (i0!=i32)?"true":"false");
 fflush(stdout); return 0;
}

static int execPickidx(DT dt, const std::string& lay, long M, long N, long K, int warmup){
 if(warmup>0){
   Prob W; if(!W.init(gH,dt,"NT",512,512,512)){
     std::vector<hipblasLtMatmulHeuristicResult_t> res(4); int nres=0;
     if(!W.heuristic(32ull<<20,4,res.data(),&nres)&&nres>0)
       for(int i=0;i<warmup;i++) W.run(&res[0].algo,gWs,MAXWS);
     hipDeviceSynchronize();
   }
 }
 Prob P; int rc=P.init(gH,dt,lay,M,N,K);
 if(rc){ printf("{\"mode\":\"pickidx\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"warmup\":%d,\"error\":\"init rc=%d\"}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K,warmup,rc); fflush(stdout); return 0; }
 std::vector<hipblasLtMatmulHeuristicResult_t> res(16); int nres=0;
 rc=P.heuristic(32ull<<20,16,res.data(),&nres);
 int idx = (!rc&&nres>0)? hipblaslt_ext::getIndexFromAlgo(res[0].algo) : -1;
 printf("{\"mode\":\"pickidx\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"warmup\":%d,"
        "\"heuristic_rc\":%d,\"n_candidates\":%d,\"pick_index\":%d}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K,warmup,rc,nres,idx);
 fflush(stdout); return 0;
}

static int execBatch(DT dt, const std::string& lay, long M, long N, long K, long B, const std::string& smode,
                     const std::string& doutReq=""){
 Prob P; int rc=P.init(gH,dt,lay,M,N,K);
 if(rc){ printf("{\"mode\":\"batch\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B\":%ld,\"error\":\"init rc=%d\"}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K,B,rc); fflush(stdout); return 0; }
 bool bcast = smode=="bcast";
 bool dBf16 = (doutReq=="bf16") || !P.dIsF32;
 size_t dEszB = dBf16?2:4;
 hipDataType dTypeB = dBf16?HIP_R_16BF:HIP_R_32F;
 size_t dBytes=(size_t)B*P.dPer*dEszB;
 void* dDb=nullptr;
 // Full-stride mode needs batch-sized A/B (Prob allocated single-batch).
 void* dAb=P.dA; void* dBb=P.dB;
 if(!bcast){
   size_t aB=(size_t)B*P.aPer*P.esz, bB=(size_t)B*P.bPer*P.esz;
   if((double)aB+bB+dBytes > 13.0*1073741824.0){ printf("{\"mode\":\"batch\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B\":%ld,\"error\":\"batch operands too big\"}\n",
     fmtName(dt).c_str(), lay.c_str(), M,N,K,B); fflush(stdout); return 0; }
   if(hipMalloc(&dAb,aB)||hipMalloc(&dBb,bB)){ printf("{\"mode\":\"batch\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B\":%ld,\"error\":\"AB alloc failed\"}\n",
     fmtName(dt).c_str(), lay.c_str(), M,N,K,B); fflush(stdout); return 0; }
   for(long b=0;b<B;b++){
     hipMemcpy((unsigned char*)dAb+(size_t)b*P.aPer*P.esz, P.dA, (size_t)P.aPer*P.esz, hipMemcpyDeviceToDevice);
     hipMemcpy((unsigned char*)dBb+(size_t)b*P.bPer*P.esz, P.dB, (size_t)P.bPer*P.esz, hipMemcpyDeviceToDevice);
   }
 }
 if(hipMalloc(&dDb,dBytes)){ printf("{\"mode\":\"batch\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B\":%ld,\"error\":\"D alloc failed\"}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K,B); fflush(stdout); if(dAb!=P.dA)hipFree(dAb); if(dBb!=P.dB)hipFree(dBb); return 0; }
 hipblasLtMatrixLayout_t la2=nullptr,lb2=nullptr,lc2=nullptr;
 auto mk=[&](hipblasLtMatrixLayout_t* out, hipDataType t, long r, long c, long ld, int64_t stride)->int{
   if(hipblasLtMatrixLayoutCreate(out,t,r,c,ld)) return 1;
   int64_t bc=B;
   if(hipblasLtMatrixLayoutSetAttribute(*out,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc))) return 2;
   if(hipblasLtMatrixLayoutSetAttribute(*out,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride,sizeof(stride))) return 3;
   return 0; };
 int64_t sA = bcast?0:(int64_t)P.aPer, sB = bcast?0:(int64_t)P.bPer, sD=(int64_t)P.dPer;
 int mrc = mk(&la2,P.T,P.aR,P.aC,P.aLd,sA) || mk(&lb2,P.T,P.bR,P.bC,P.bLd,sB) || mk(&lc2,dTypeB,M,N,M,sD);
 if(mrc){ printf("{\"mode\":\"batch\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B\":%ld,\"error\":\"batch layout rc=%d\"}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K,B,mrc); fflush(stdout);
   if(la2)hipblasLtMatrixLayoutDestroy(la2); if(lb2)hipblasLtMatrixLayoutDestroy(lb2); if(lc2)hipblasLtMatrixLayoutDestroy(lc2);
   hipFree(dDb); if(dAb!=P.dA)hipFree(dAb); if(dBb!=P.dB)hipFree(dBb); return 0; }
 hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
 uint64_t wsB=32ull<<20; hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsB,sizeof(wsB));
 std::vector<hipblasLtMatmulHeuristicResult_t> res(16); int nres=0;
 auto hst=hipblasLtMatmulAlgoGetHeuristic(gH,P.op,la2,lb2,lc2,lc2,pref,16,res.data(),&nres);
 hipblasLtMatmulPreferenceDestroy(pref);
 if(hst||!nres){ printf("{\"mode\":\"batch\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B\":%ld,\"stride\":\"%s\",\"error\":\"heuristic st=%d n=%d\"}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K,B, smode.c_str(), (int)hst, nres); fflush(stdout);
   hipblasLtMatrixLayoutDestroy(la2); hipblasLtMatrixLayoutDestroy(lb2); hipblasLtMatrixLayoutDestroy(lc2); hipFree(dDb);
   if(dAb!=P.dA)hipFree(dAb); if(dBb!=P.dB)hipFree(dBb); return 0; }
 int idx=hipblaslt_ext::getIndexFromAlgo(res[0].algo);
 auto runB=[&]()->hipblasStatus_t{
   return hipblasLtMatmul(gH,P.op,&P.alpha,dAb,la2,dBb,lb2,&P.beta,dDb,lc2,dDb,lc2,&res[0].algo,gWs,MAXWS,0); };
 double ms=-1;
 if(!runB() && !hipDeviceSynchronize()){
   for(int i=0;i<2;i++) runB(); hipDeviceSynchronize();
   hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
   hipEventRecord(a); runB(); hipEventRecord(b); hipDeviceSynchronize();
   float t1; hipEventElapsedTime(&t1,a,b); hipEventDestroy(a); hipEventDestroy(b);
   double per1 = t1; // ms for the whole batch call
   int iters = per1<0.5?20 : per1<5?5 : 1;
   std::vector<double> tot;
   for(int r=0;r<3;r++){ hipEventCreate(&a); hipEventCreate(&b);
     hipEventRecord(a); for(int i=0;i<iters;i++) runB(); hipEventRecord(b); hipDeviceSynchronize();
     float t; hipEventElapsedTime(&t,a,b); tot.push_back(t/iters); hipEventDestroy(a); hipEventDestroy(b); }
   std::sort(tot.begin(),tot.end()); ms=tot[1];
 }
 // correctness on batch element 0
 double rel=-1,mx=-1; long nc=0; bool sm=false;
 if(ms>0){
   if(dBf16 && P.dIsF32){ // convert batch-0 BF16 -> FP32 into P.sD for the checker
     std::vector<unsigned char> tmp((size_t)P.dPer*2);
     hipMemcpy(tmp.data(),dDb,tmp.size(),hipMemcpyDeviceToHost);
     for(size_t i=0;i<P.dPer;i++){ uint16_t u; memcpy(&u,&tmp[i*2],2); float v=b2f(u); memcpy(&P.sD[i*4],&v,4); }
   } else if(dBf16 && !P.dIsF32){
     hipMemcpy(P.sD.data(),dDb,P.sD.size(),hipMemcpyDeviceToHost);
   } else {
     hipMemcpy(P.sD.data(),dDb,P.sD.size(),hipMemcpyDeviceToHost);
   }
   checkGivenD(P,&rel,&mx,&nc,&sm); }
 printf("{\"mode\":\"batch\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"B\":%ld,\"stride\":\"%s\",\"dout\":\"%s\","
        "\"n_candidates\":%d,\"pick_index\":%d,\"batch_ms\":%.6f,\"per_gemm_us\":%.4f,\"rel_l2\":%.6g,\"max_abs_err\":%.6g,\"n_checked\":%ld}\n",
   fmtName(dt).c_str(), lay.c_str(), M,N,K,B, smode.c_str(), dBf16?"bf16":"f32", nres, idx, ms,
   ms>0? ms*1000.0/B : -1, rel, mx, nc);
 fflush(stdout);
 hipblasLtMatrixLayoutDestroy(la2); hipblasLtMatrixLayoutDestroy(lb2); hipblasLtMatrixLayoutDestroy(lc2);
 hipFree(dDb); if(dAb!=P.dA)hipFree(dAb); if(dBb!=P.dB)hipFree(dBb); return 0;
}

// splitk (NT only): native = chunks 1; else K-split partials accumulated
// host-side in FP32, or rounded through FP16 after every chunk add.
static int execSplitk(DT dt, long M, long N, long K, int chunks, const std::string& accum){
 Prob P; int rc=P.init(gH,dt,"NT",M,N,K);
 if(rc){ printf("{\"mode\":\"splitk\",\"fmt\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"chunks\":%d,\"accum\":\"%s\",\"error\":\"init rc=%d\"}\n",
   fmtName(dt).c_str(), M,N,K,chunks,accum.c_str(),rc); fflush(stdout); return 0; }
 if(!P.dIsF32){ printf("{\"mode\":\"splitk\",\"fmt\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"chunks\":%d,\"accum\":\"%s\",\"error\":\"needs f32 out\"}\n",
   fmtName(dt).c_str(), M,N,K,chunks,accum.c_str()); fflush(stdout); return 0; }
 std::vector<hipblasLtMatmulHeuristicResult_t> res(8); int nres=0;
 // timing: whole chunk sequence, D reused
 auto runChunks=[&](bool withAlgo)->double{
   long base=K/chunks, rem=K%chunks;
   hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
   hipEventRecord(a);
   for(int c=0;c<chunks;c++){
     long kc=base+(c<rem?1:0), c0=c*base+std::min((long)c,rem);
     if(kc<=0) continue;
     hipblasLtMatrixLayout_t la2=nullptr,lb2=nullptr;
     hipblasLtMatrixLayoutCreate(&la2,P.T,M,kc,M);
     hipblasLtMatrixLayoutCreate(&lb2,P.T,N,kc,N);
     void* pa=(unsigned char*)P.dA+(size_t)c0*M*P.esz;
     void* pb=(unsigned char*)P.dB+(size_t)c0*N*P.esz;
     if(withAlgo){
       hipblasLtMatmul(gH,P.op,&P.alpha,pa,la2,pb,lb2,&P.beta,P.dD,P.lc,P.dD,P.lc,&res[0].algo,gWs,MAXWS,0);
     }
     hipblasLtMatrixLayoutDestroy(la2); hipblasLtMatrixLayoutDestroy(lb2);
   }
   hipEventRecord(b); hipDeviceSynchronize();
   float t; hipEventElapsedTime(&t,a,b); hipEventDestroy(a); hipEventDestroy(b);
   return t;
 };
 // need an algo valid for chunk shapes: heuristic on the FIRST chunk shape
 {
   long kc=K/chunks+(K%chunks?1:0);
   hipblasLtMatrixLayout_t la2=nullptr,lb2=nullptr;
   hipblasLtMatrixLayoutCreate(&la2,P.T,M,kc,M);
   hipblasLtMatrixLayoutCreate(&lb2,P.T,N,kc,N);
   hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
   uint64_t wsB=32ull<<20; hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsB,sizeof(wsB));
   auto st=hipblasLtMatmulAlgoGetHeuristic(gH,P.op,la2,lb2,P.lc,P.lc,pref,8,res.data(),&nres);
   hipblasLtMatmulPreferenceDestroy(pref);
   hipblasLtMatrixLayoutDestroy(la2); hipblasLtMatrixLayoutDestroy(lb2);
   if(st||!nres){ printf("{\"mode\":\"splitk\",\"fmt\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"chunks\":%d,\"accum\":\"%s\",\"error\":\"chunk heuristic st=%d\"}\n",
     fmtName(dt).c_str(), M,N,K,chunks,accum.c_str(),(int)st); fflush(stdout); return 0; }
 }
 runChunks(true); // warm
 std::vector<double> ts; for(int r=0;r<3;r++) ts.push_back(runChunks(true));
 std::sort(ts.begin(),ts.end()); double ms=ts[1];
 // check pass: sequential chunk runs, host accumulation
 std::vector<float> acc(P.dPer,0.f);
 long base=K/chunks, rem=K%chunks;
 std::vector<unsigned char> chunkD(P.sD.size());
 for(int c=0;c<chunks;c++){
   long kc=base+(c<rem?1:0), c0=c*base+std::min((long)c,rem);
   if(kc<=0) continue;
   hipblasLtMatrixLayout_t la2=nullptr,lb2=nullptr;
   hipblasLtMatrixLayoutCreate(&la2,P.T,M,kc,M);
   hipblasLtMatrixLayoutCreate(&lb2,P.T,N,kc,N);
   void* pa=(unsigned char*)P.dA+(size_t)c0*M*P.esz;
   void* pb=(unsigned char*)P.dB+(size_t)c0*N*P.esz;
   hipblasLtMatmul(gH,P.op,&P.alpha,pa,la2,pb,lb2,&P.beta,P.dD,P.lc,P.dD,P.lc,&res[0].algo,gWs,MAXWS,0);
   hipDeviceSynchronize();
   hipMemcpy(chunkD.data(),P.dD,chunkD.size(),hipMemcpyDeviceToHost);
   for(size_t i=0;i<P.dPer;i++){ float part; memcpy(&part,&chunkD[i*4],4);
     float v=acc[i]+part;
     if(accum=="fp16") v=h2f(f2h(v));
     acc[i]=v; }
   hipblasLtMatrixLayoutDestroy(la2); hipblasLtMatrixLayoutDestroy(lb2);
 }
 memcpy(P.sD.data(),acc.data(),P.sD.size());
 double rel=-1,mx=-1; long nc=0; bool sm=false; checkGivenD(P,&rel,&mx,&nc,&sm);
 int idx=hipblaslt_ext::getIndexFromAlgo(res[0].algo);
 printf("{\"mode\":\"splitk\",\"fmt\":\"%s\",\"layout\":\"NT\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"chunks\":%d,\"accum\":\"%s\","
        "\"pick_index\":%d,\"total_ms\":%.6f,\"rel_l2\":%.6g,\"max_abs_err\":%.6g,\"n_checked\":%ld,\"sampled\":%s}\n",
   fmtName(dt).c_str(), M,N,K,chunks,accum.c_str(), idx, ms, rel, mx, nc, sm?"true":"false");
 fflush(stdout); return 0;
}

// degen: raw stage-traced degenerate call, one case per process.
static int execDegen(DT dt, const std::string& lay, const std::string& cs){
 long M=64,N=64,K=64; bool aliasA=false, aliasB=false;
 if(cs=="m0") M=0; else if(cs=="n0") N=0; else if(cs=="k0") K=0;
 else if(cs=="one"){ M=1;N=1;K=1; } else if(cs=="k1"){ K=1; }
 else if(cs=="mn1"){ M=1;N=1; }
 else if(cs=="aliasA") aliasA=true; else if(cs=="aliasB") aliasB=true;
 bool tn = lay=="TN"||lay=="TT", nt = lay=="NT"||lay=="TT";
 hipDataType T = dt==DT::E4M3?HIP_R_8F_E4M3:(dt==DT::E5M2?HIP_R_8F_E5M2:HIP_R_16BF);
 size_t esz = dt==DT::BF16?2:1;
 long aR=tn?K:M, aC=tn?M:K, bR=nt?N:K, bC=nt?K:N;
 auto J=[&](const char* stage, int st, const std::string& note=""){
   printf("{\"mode\":\"degen\",\"fmt\":\"%s\",\"layout\":\"%s\",\"case\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"stage\":\"%s\",\"status\":%d%s}\n",
     fmtName(dt).c_str(), lay.c_str(), cs.c_str(), M,N,K, stage, st,
     note.empty()?"":(",\"note\":\""+note+"\"").c_str()); fflush(stdout); };
 hipblasLtMatmulDesc_t op=nullptr;
 int st=hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F); J("desc_create",st);
 if(st) return 0;
 hipblasOperation_t oa=tn?HIPBLAS_OP_T:HIPBLAS_OP_N, ob=nt?HIPBLAS_OP_T:HIPBLAS_OP_N;
 hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&oa,sizeof(oa));
 hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&ob,sizeof(ob));
 void *dA=nullptr,*dB=nullptr,*dD=nullptr,*dSA=nullptr,*dSB=nullptr;
 size_t aN=(size_t)std::max(1L,aR*aC), bN=(size_t)std::max(1L,bR*bC), dN=(size_t)std::max(1L,M*N);
 hipMalloc(&dA,aN*esz); hipMalloc(&dB,bN*esz); hipMalloc(&dD,dN*4);
 hipMemset(dA,0x3c,aN*esz); hipMemset(dB,0x3c,bN*esz);
 if(dt!=DT::BF16){ float one=1.f; hipMalloc(&dSA,4); hipMalloc(&dSB,4);
   hipMemcpy(dSA,&one,4,hipMemcpyHostToDevice); hipMemcpy(dSB,&one,4,hipMemcpyHostToDevice);
   void* pA=dSA; void* pB=dSB;
   hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,&pA,sizeof(pA));
   hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,&pB,sizeof(pB)); }
 hipblasLtMatrixLayout_t la=nullptr,lb=nullptr,lc=nullptr;
 st=hipblasLtMatrixLayoutCreate(&la,T,aR,aC,std::max(1L,aR)); J("layoutA",st); if(st) return 0;
 st=hipblasLtMatrixLayoutCreate(&lb,T,bR,bC,std::max(1L,bR)); J("layoutB",st); if(st) return 0;
 st=hipblasLtMatrixLayoutCreate(&lc,HIP_R_32F,M,N,std::max(1L,M)); J("layoutC",st); if(st) return 0;
 hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
 uint64_t wsB=32ull<<20; hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsB,sizeof(wsB));
 std::vector<hipblasLtMatmulHeuristicResult_t> res(8); int nres=0;
 st=hipblasLtMatmulAlgoGetHeuristic(gH,op,la,lb,lc,lc,pref,8,res.data(),&nres);
 J("heuristic",st,"n="+std::to_string(nres));
 hipblasLtMatmulPreferenceDestroy(pref);
 if(st||!nres) return 0;
 float alpha=1.f, beta=0.f;
 void* outD = aliasA? dA : (aliasB? dB : dD);
 st=hipblasLtMatmul(gH,op,&alpha,dA,la,dB,lb,&beta,outD,lc,outD,lc,&res[0].algo,gWs,MAXWS,0);
 J("matmul",st);
 int sy=hipDeviceSynchronize(); J("sync",sy);
 if(!st && !sy && M>0 && N>0){
   std::vector<float> hD((size_t)M*N);
   hipMemcpy(hD.data(),outD,hD.size()*4,hipMemcpyDeviceToHost);
   double mx=0; for(float v:hD) if(std::isfinite(v)) mx=std::max(mx,(double)fabs(v));
   printf("{\"mode\":\"degen\",\"fmt\":\"%s\",\"layout\":\"%s\",\"case\":\"%s\",\"stage\":\"output_scan\",\"status\":0,\"max_abs_finite\":%.6g}\n",
     fmtName(dt).c_str(), lay.c_str(), cs.c_str(), mx); fflush(stdout);
 }
 return 0;
}

// ---------------- dispatch ----------------
static bool parseCommon(char** a, int n, DT& dt, std::string& lay, long& M, long& N, long& K){
 if(n<5) return false; if(!parseFmt(a[0],dt)) return false;
 lay=a[1]; M=atol(a[2]); N=atol(a[3]); K=atol(a[4]); return true;
}
static int dispatch(std::vector<std::string> t){
 if(t.empty()) return 0;
 const std::string& mode=t[0];
 std::vector<char*> a; for(size_t i=1;i<t.size();i++) a.push_back((char*)t[i].c_str());
 int n=(int)a.size();
 DT dt; std::string lay; long M,N,K;
 auto opt=[&](const char* name, const char* dflt)->std::string{
   for(int i=0;i+1<n;i++) if(t[i+1]==name) return t[i+2]; return dflt; };
 if(mode=="pick"||mode=="ldpad"){
   if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string fill=opt("--fill","dyadic");
   int topN=atoi(opt("--top","8").c_str()), want=atoi(opt("--want","16").c_str());
   uint64_t ws=atol(opt("--ws","32").c_str());
   if(mode=="pick") return execPick(dt,lay,M,N,K,fill,topN,want,ws);
   long padA=atol(opt("--padA","0").c_str()), padB=atol(opt("--padB","0").c_str());
   // padded cell + unpadded baseline in the same cell record pair
   std::string extra="\"ldpad\":{\"padA\":"+std::to_string(padA)+",\"padB\":"+std::to_string(padB)+"}";
   execPick(dt,lay,M,N,K,fill,topN,want,ws,padA,padB,"ldpad",extra);
   execPick(dt,lay,M,N,K,fill,topN,want,ws,0,0,"ldpad_base",extra);
   return 0;
 }
 if(mode=="census"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execCensus(dt,lay,M,N,K); }
 if(mode=="wsflip"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execWsflip(dt,lay,M,N,K); }
 if(mode=="pickidx"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   int w = n>5?atoi(a[5]):0; return execPickidx(dt,lay,M,N,K,w); }
 if(mode=="batch"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   long B = n>5?atol(a[5]):1; std::string sm = n>6?a[6]:"full";
   std::string doutReq=opt("--dout",""); return execBatch(dt,lay,M,N,K,B,sm,doutReq); }
 if(mode=="splitk"){ if(n<6) return 2; DT d2; if(!parseFmt(a[0],d2)) return 2;
   return execSplitk(d2, atol(a[1]), atol(a[2]), atol(a[3]), atoi(a[4]), a[5]); }
 if(mode=="degen"){ if(n<3) return 2; DT d2; if(!parseFmt(a[0],d2)) return 2; return execDegen(d2, a[1], a[2]); }
 fprintf(stderr,"unknown mode %s\n", mode.c_str()); return 2;
}

int main(int argc, char** argv){
 setenv("TENSILE_AUTO_GSU_ALGO","1",0);
 int ndev=0; hipGetDeviceCount(&ndev); int dev=-1; std::string devName;
 for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
  if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; devName=pr.name; break; } }
 if(dev<0){ fprintf(stderr,"RX 9070 XT not found by name among %d devices\n",ndev); return 3; }
 hipSetDevice(dev);
 hipblasLtHandle_t H; if(hipblasLtCreate(&H)){ fprintf(stderr,"hipblasLtCreate failed\n"); return 4; }
 gH=H;
 if(hipMalloc(&gWs,MAXWS)){ fprintf(stderr,"ws alloc failed\n"); return 5; }
 if(argc>=3 && std::string(argv[1])=="run"){
   std::ifstream f(argv[2]); if(!f){ fprintf(stderr,"cannot open %s\n",argv[2]); return 2; }
   std::vector<std::vector<std::string>> cells; std::string ln;
   while(std::getline(f,ln)){
     std::string s=ln.substr(0,ln.find('#')); std::istringstream is(s);
     std::vector<std::string> t; std::string w; while(is>>w) t.push_back(w);
     if(!t.empty()) cells.push_back(t);
   }
   printf("{\"mode\":\"header\",\"device\":\"%s\",\"cells\":%zu}\n", devName.c_str(), cells.size()); fflush(stdout);
   for(size_t i=0;i<cells.size();i++){
     std::string joined; for(auto& w:cells[i]){ joined+=w; joined+=" "; }
     printf("{\"progress\":%zu,\"of\":%zu,\"cell\":\"%s\"}\n", i+1, cells.size(), joined.c_str()); fflush(stdout);
     dispatch(cells[i]);
   }
   printf("{\"mode\":\"footer\",\"done\":%zu}\n", cells.size()); fflush(stdout);
 } else {
   std::vector<std::string> t; for(int i=1;i<argc;i++) t.push_back(argv[i]);
   printf("{\"mode\":\"header\",\"device\":\"%s\",\"cells\":1}\n", devName.c_str()); fflush(stdout);
   int rc=dispatch(t);
   hipFree(gWs); hipblasLtDestroy(H); return rc;
 }
 hipFree(gWs); hipblasLtDestroy(H); return 0;
}
