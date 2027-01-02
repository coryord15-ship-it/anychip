#!/usr/bin/env python3
"""WHY phase harness: whybench.cpp — generalised Prob-pattern bench with
FP16/FP32/BF16/E4M3/E5M2 operands. Modes: cands, wscurve, runidx.
This module holds the C++ source; build/run jobs import it."""
CPP = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <fstream>
#include <sstream>

static void* gWs = nullptr;
static const size_t MAXWS = 512ull << 20;
static hipblasLtHandle_t gH = nullptr;

struct Lcg { uint64_t s; explicit Lcg(uint64_t x):s(x){}
 uint64_t next(){ s=s*6364136223846793005ULL+1442695040888963407ULL; return s>>11; }
 double uni(){ return (next()&((1ULL<<52)-1))*(1.0/(1ULL<<52)); } };

enum class DT { FP16, BF16, FP32, E4M3, E5M2 };
static bool parseFmt(const std::string& s, DT& d){
 if(s=="fp16"){d=DT::FP16;return true;} if(s=="bf16"){d=DT::BF16;return true;}
 if(s=="fp32"){d=DT::FP32;return true;} if(s=="e4m3"){d=DT::E4M3;return true;}
 if(s=="e5m2"){d=DT::E5M2;return true;} return false; }
static std::string fmtName(DT d){ switch(d){case DT::FP16:return "fp16";case DT::BF16:return "bf16";
 case DT::FP32:return "fp32";case DT::E4M3:return "e4m3";default:return "e5m2";} }
static hipDataType hipType(DT d){ switch(d){case DT::FP16:return HIP_R_16F;case DT::BF16:return HIP_R_16BF;
 case DT::FP32:return HIP_R_32F;case DT::E4M3:return HIP_R_8F_E4M3;default:return HIP_R_8F_E5M2;} }
static size_t eszOf(DT d){ switch(d){case DT::FP16:case DT::BF16:return 2;case DT::FP32:return 4;default:return 1;} }

static uint16_t f2b(float v){ uint32_t u; memcpy(&u,&v,4);
 uint32_t lsb=(u>>16)&1; u=(u+0x7FFF+lsb)&0xFFFF0000u; return (uint16_t)(u>>16); }
static float b2f(uint16_t h){ uint32_t u=((uint32_t)h)<<16; float v; memcpy(&v,&u,4); return v; }

// FP8 decode tables (OCP): returns value of code (sign applied by caller for mag table)
static double fp8_decode_mag(DT d, int code){
 int eb = (d==DT::E4M3)?4:5, mb = (d==DT::E4M3)?3:2, bias = (d==DT::E4M3)?7:15;
 int e = (code>>mb)&((1<<eb)-1), m = code&((1<<mb)-1);
 if(e==((1<<eb)-1)){
   if(d==DT::E4M3){ if(m==(1<<mb)-1) return NAN; return (1.0+m/(double)(1<<mb))*pow(2.0,e-bias); }
   if(m==0) return INFINITY; return NAN; }
 if(e==0) return (m/(double)(1<<mb))*pow(2.0,1-bias);
 return (1.0+m/(double)(1<<mb))*pow(2.0,e-bias); }
static std::vector<double> gMagVals; static std::vector<int> gMagCodes;
static void buildMag(DT d){ gMagVals.clear(); gMagCodes.clear();
 for(int c=0;c<128;c++){ double v=fp8_decode_mag(d,c); if(std::isfinite(v)){ gMagVals.push_back(v); gMagCodes.push_back(c);} } }
static int fp8_encode_mag(DT d, double x){
 if(gMagVals.empty()||true){ if(gMagVals.empty()) buildMag(d); }
 // nearest by RNE over magnitude table (ascending)
 int n=gMagVals.size();
 if(x<=gMagVals[0]) return gMagCodes[0];
 if(x>=gMagVals[n-1]){
   double top=gMagVals[n-1], step=top-gMagVals[n-2], mid=top+step/2;
   if(x<mid) return gMagCodes[n-1];
   if(d==DT::E5M2 && x>mid) return 0x7C; // inf code
   return gMagCodes[n-1]; }
 int i=std::lower_bound(gMagVals.begin(),gMagVals.end(),x)-gMagVals.begin();
 if(gMagVals[i]==x) return gMagCodes[i];
 double lo=gMagVals[i-1], hi=gMagVals[i];
 if(x-lo<hi-x) return gMagCodes[i-1];
 if(hi-x<x-lo) return gMagCodes[i];
 int lm=gMagCodes[i-1]&((d==DT::E4M3)?7:3); return (lm%2==0)?gMagCodes[i-1]:gMagCodes[i]; }

struct Prob {
 hipblasLtHandle_t H; DT dt; std::string lay; long M,N,K;
 bool tn=false, nt=false; size_t esz=1;
 long aR=0,aC=0,bR=0,bC=0; long padA=0,padB=0; long aLd=0,bLd=0;
 std::vector<unsigned char> sA,sB,sD;
 void *dA=nullptr,*dB=nullptr,*dD=nullptr,*dSA=nullptr,*dSB=nullptr;
 hipblasLtMatmulDesc_t op=nullptr;
 hipblasLtMatrixLayout_t la=nullptr,lb=nullptr,lc=nullptr;
 float alpha=1.f, beta=0.f; hipDataType T=HIP_R_16F;
 std::string fill="dyadic";
 float scaleA=1.f, scaleB=1.f;
 bool halfOut=false; // D stored in the input dtype (wave-3 bench v2 behaviour) instead of FP32
 bool isFp8() const { return dt==DT::E4M3||dt==DT::E5M2; }
 float decD(size_t i) const { if(!halfOut){ float v; memcpy(&v,&sD[i*4],4); return v; }
   return decStored(sD,i); }
 void storeVal(std::vector<unsigned char>& s, size_t i, float v){
   unsigned char* p=&s[i*esz];
   switch(dt){
     case DT::FP16: { __half h=__float2half(v); memcpy(p,&h,2); break; }
     case DT::BF16: { uint16_t u=f2b(v); memcpy(p,&u,2); break; }
     case DT::FP32: { memcpy(p,&v,4); break; }
     default: { double a=fabs((double)v); int c=fp8_encode_mag(dt,a); if(v<0) c|=0x80; *p=(unsigned char)c; }
   } }
 float decStored(const std::vector<unsigned char>& s, size_t i) const {
   const unsigned char* p=&s[i*esz];
   switch(dt){
     case DT::FP16: { __half h; memcpy(&h,p,2); return __half2float(h); }
     case DT::BF16: { uint16_t u; memcpy(&u,p,2); return b2f(u); }
     case DT::FP32: { float v; memcpy(&v,p,4); return v; }
     default: { int c=*p; double v=fp8_decode_mag(dt,c&0x7F); return (c&0x80)?-(float)v:(float)v; }
   } }
 float genVal(uint64_t i, bool isB){
   if(fill=="dyadic"){
     if(!isB) return ((int)((i*2654435761u>>13)%17)-8)*0.0625f;
     return ((int)((i*40503u>>7)%13)-6)*0.0625f; }
   Lcg g(0x9e3779b97f4a7c15ULL + i*0x2545F4914F6CDD1DULL + (isB?0x1234567ULL:0));
   double u=g.uni(), u2=g.uni();
   if(fill=="rand") return (float)(-1.0+4.0*u);
   if(fill=="wide"){ double mag=pow(10.0,-6.0+8.0*u); return (float)((u2<0.5?-1.0:1.0)*mag); }
   if(fill=="denorm"){ double mag=ldexp(0.25+0.75*u,-13); return (float)((u2<0.5?-1.0:1.0)*mag); }
   if(fill=="floor"){ double mag=0.01+0.99*u; return (float)((u2<0.5?-1.0:1.0)*mag); }
   if(fill.rfind("mix",0)==0){ int pct=atoi(fill.c_str()+3);
     if((int)(u2*100.0)<pct){ double mag=ldexp(0.25+0.75*g.uni(),-13); return (float)((g.uni()<0.5?-1.0:1.0)*mag); }
     return (float)(-1.0+4.0*u); }
   return 0.f; }
 int init(hipblasLtHandle_t h, DT d, const std::string& l, long m, long n, long k,
          long pa=0, long pb=0, const std::string& fl="dyadic", bool hout=false){
  H=h; dt=d; lay=l; M=m; N=n; K=k; padA=pa; padB=pb; fill=fl; halfOut=hout;
  tn = lay=="TN"||lay=="TT"; nt = lay=="NT"||lay=="TT";
  esz = eszOf(dt); T = hipType(dt);
  aR=tn?K:M; aC=tn?M:K; bR=nt?N:K; bC=nt?K:N;
  aLd=aR+padA; bLd=bR+padB;
  size_t aPer=(size_t)aLd*aC, bPer=(size_t)bLd*bC, dPer=(size_t)M*N;
  size_t aAlloc=aPer*esz, bAlloc=bPer*esz;
  if((double)aAlloc+bAlloc+(double)dPer*4.0 > 13.0*1073741824.0) return 9;
  sA.assign(aAlloc,0); sB.assign(bAlloc,0); sD.assign(dPer*(halfOut?esz:4),0);
  for(long c=0;c<aC;c++) for(long r=0;r<aR;r++) storeVal(sA,(size_t)c*aLd+r,genVal((size_t)c*aR+r,false));
  for(long c=0;c<bC;c++) for(long r=0;r<bR;r++) storeVal(sB,(size_t)c*bLd+r,genVal((size_t)c*bR+r,true));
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
    if(hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,&pA,sizeof(pA))||
       hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,&pB,sizeof(pB))) return 7;
  }
  if(hipblasLtMatrixLayoutCreate(&la,T,aR,aC,aLd)||hipblasLtMatrixLayoutCreate(&lb,T,bR,bC,bLd)||
     hipblasLtMatrixLayoutCreate(&lc,halfOut?T:HIP_R_32F,M,N,M)) return 5;
  return 0; }
 ~Prob(){ if(dA)hipFree(dA); if(dB)hipFree(dB); if(dD)hipFree(dD); if(dSA)hipFree(dSA); if(dSB)hipFree(dSB);
  if(la)hipblasLtMatrixLayoutDestroy(la); if(lb)hipblasLtMatrixLayoutDestroy(lb); if(lc)hipblasLtMatrixLayoutDestroy(lc);
  if(op)hipblasLtMatmulDescDestroy(op); }
 int heuristic(uint64_t wsBytes, int want, hipblasLtMatmulHeuristicResult_t* res, int* nres){
  hipblasLtMatmulPreference_t pref; if(hipblasLtMatmulPreferenceCreate(&pref)) return 10;
  hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsBytes,sizeof(wsBytes));
  auto st=hipblasLtMatmulAlgoGetHeuristic(H,op,la,lb,lc,lc,pref,want,res,nres);
  hipblasLtMatmulPreferenceDestroy(pref);
  return (st||!*nres)?(int)st+100:0; }
 hipblasStatus_t run(const hipblasLtMatmulAlgo_t* algo, void* ws, size_t wsSize){
  return hipblasLtMatmul(H,op,&alpha,dA,la,dB,lb,&beta,dD,lc,dD,lc,algo,ws,wsSize,0); }
 float avalS(long m, long k) const { long r=tn?k:m, c=tn?m:k; return decStored(sA,(size_t)c*aLd+r); }
 float bvalS(long k, long n) const { long r=nt?n:k, c=nt?k:n; return decStored(sB,(size_t)c*bLd+r); }
 double timeAlgo(const hipblasLtMatmulAlgo_t* algo, void* ws, size_t wsSize){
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
  std::sort(ms.begin(),ms.end()); return ms[1]; }
 // sampled FP64 refcheck + D statistics; call after a run()
 bool refCheck(double* relL2, double* maxAbs, double* dMax, double* zeroShare, long* nanCnt, long* nChecked){
  if(hipMemcpy(sD.data(),dD,sD.size(),hipMemcpyDeviceToHost)) return false;
  long total=M*N; long want=std::min<long>(total,1024); if(want<1) want=total;
  double num=0, den=0, mx=0, dm=0; long zc=0, nn=0;
  for(long i=0;i<total;i++){ float v=decD(i);
    if(std::isnan(v)) nn++; if(v==0.f) zc++; dm=std::max(dm,(double)fabsf(v)); }
  *dMax=dm; *zeroShare=total?(double)zc/total:0; *nanCnt=nn;
  for(long s=0;s<want;s++){ long idx=(long)((double)s*(total-1)/std::max(1L,want-1)); long m=idx%M, n=idx/M;
   double acc=0; for(long k=0;k<K;k++) acc+=(double)avalS(m,k)*(double)bvalS(k,n);
   float got=decD(idx);
   double diff=(double)got-acc; num+=diff*diff; den+=acc*acc; mx=std::max(mx,fabs(diff)); }
  *relL2 = den>0? sqrt(num/den) : 0.0; *maxAbs=mx; *nChecked=want; return true; }
};

static std::string opt(const std::vector<std::string>& t, const char* name, const char* dflt){
 for(size_t i=1;i+1<t.size();i++) if(t[i]==name) return t[i+1]; return dflt; }

static int execCands(const std::vector<std::string>& t){
 DT dt; if(!parseFmt(t[1],dt)) return 2; std::string lay=t[2];
 long M=atol(t[3].c_str()), N=atol(t[4].c_str()), K=atol(t[5].c_str());
 long padB=atol(opt(t,"--padB","0").c_str());
 uint64_t wsMB=atol(opt(t,"--ws","256").c_str());
 int wantN=atoi(opt(t,"--want","24").c_str()); if(wantN>256) wantN=256;
 std::string fill=opt(t,"--fill","dyadic");
 bool hout = opt(t,"--dout","f32")=="half";
 Prob P; int rc=P.init(gH,dt,lay,M,N,K,0,padB,fill,hout);
 if(rc){ printf("{\"mode\":\"cands\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); return 0; }
 std::vector<hipblasLtMatmulHeuristicResult_t> res(wantN); int nres=0;
 rc=P.heuristic(wsMB<<20,wantN,res.data(),&nres);
 if(rc){ printf("{\"mode\":\"cands\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); return 0; }
 printf("{\"mode\":\"cands\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"padB\":%ld,\"fill\":\"%s\",\"n\":%d,\"list\":[",
   fmtName(dt).c_str(),lay.c_str(),M,N,K,padB,fill.c_str(),nres);
 for(int i=0;i<nres;i++) printf("%s[%d,%zu]", i?",":"", hipblaslt_ext::getIndexFromAlgo(res[i].algo), (size_t)res[i].workspaceSize);
 printf("]}\n"); fflush(stdout);
 for(int i=0;i<nres;i++){
   if(res[i].state!=HIPBLAS_STATUS_SUCCESS){ printf("{\"cand\":%d,\"state\":%d}\n",i,(int)res[i].state); fflush(stdout); continue; }
   double ms=-2; if(res[i].workspaceSize<=MAXWS) ms=P.timeAlgo(&res[i].algo,gWs,std::max<size_t>(res[i].workspaceSize,1));
   printf("{\"cand\":%d,\"idx\":%d,\"ws\":%zu,\"ms\":%.6f}\n", i, hipblaslt_ext::getIndexFromAlgo(res[i].algo), (size_t)res[i].workspaceSize, ms);
   fflush(stdout); }
 return 0; }

static int execWscurve(const std::vector<std::string>& t){
 DT dt; if(!parseFmt(t[1],dt)) return 2; std::string lay=t[2];
 long M=atol(t[3].c_str()), N=atol(t[4].c_str()), K=atol(t[5].c_str());
 std::string fill=opt(t,"--fill","dyadic");
 Prob P; int rc=P.init(gH,dt,lay,M,N,K,0,0,fill);
 if(rc){ printf("{\"mode\":\"wscurve\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); return 0; }
 const uint64_t ladder[]={0,4096,65536,262144,1ull<<20,4ull<<20,16ull<<20,32ull<<20,64ull<<20,128ull<<20,256ull<<20};
 for(uint64_t wsB : ladder){
   std::vector<hipblasLtMatmulHeuristicResult_t> res(24); int nres=0;
   int r=P.heuristic(wsB,24,res.data(),&nres);
   if(r){ printf("{\"ws\":%llu,\"error\":\"heuristic rc=%d\"}\n",(unsigned long long)wsB,r); fflush(stdout); continue; }
   int idx=hipblaslt_ext::getIndexFromAlgo(res[0].algo); size_t wsr=res[0].workspaceSize;
   double ms=-2; if(wsr<=MAXWS) ms=P.timeAlgo(&res[0].algo,gWs,std::max<size_t>(wsr,1));
   printf("{\"ws\":%llu,\"pick\":%d,\"pick_ws\":%zu,\"pick_ms\":%.6f,\"returned\":[",
     (unsigned long long)wsB, idx, wsr, ms);
   for(int i=0;i<nres;i++) printf("%s%d", i?",":"", hipblaslt_ext::getIndexFromAlgo(res[i].algo));
   printf("]}\n"); fflush(stdout); }
 // full candidate table at max ws
 std::vector<hipblasLtMatmulHeuristicResult_t> res(24); int nres=0;
 P.heuristic(256ull<<20,24,res.data(),&nres);
 printf("{\"mode\":\"wscurve_full\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"cands\":[",
   fmtName(dt).c_str(),lay.c_str(),M,N,K);
 for(int i=0;i<nres;i++) printf("%s[%d,%zu]", i?",":"", hipblaslt_ext::getIndexFromAlgo(res[i].algo), (size_t)res[i].workspaceSize);
 printf("]}\n"); fflush(stdout);
 return 0; }

static int execRunidx(const std::vector<std::string>& t){
 DT dt; if(!parseFmt(t[1],dt)) return 2; std::string lay=t[2];
 long M=atol(t[3].c_str()), N=atol(t[4].c_str()), K=atol(t[5].c_str());
 int wantIdx=atoi(t[6].c_str());
 std::string fill=opt(t,"--fill","dyadic");
 bool hout = opt(t,"--dout","f32")=="half";
 int wantN=atoi(opt(t,"--want","24").c_str());
 uint64_t wsMB=atol(opt(t,"--ws","256").c_str());
 Prob P; int rc=P.init(gH,dt,lay,M,N,K,0,0,fill,hout);
 if(rc){ printf("{\"mode\":\"runidx\",\"error\":\"init rc=%d\"}\n",rc); fflush(stdout); return 0; }
 std::vector<hipblasLtMatmulHeuristicResult_t> res(24); int nres=0;
 rc=P.heuristic(wsMB<<20,wantN,res.data(),&nres);
 if(rc){ printf("{\"mode\":\"runidx\",\"error\":\"heuristic rc=%d\"}\n",rc); fflush(stdout); return 0; }
 int sel=-1;
 if(wantIdx<0) sel=0; else for(int i=0;i<nres;i++) if(hipblaslt_ext::getIndexFromAlgo(res[i].algo)==wantIdx){ sel=i; break; }
 if(sel<0){ printf("{\"mode\":\"runidx\",\"error\":\"idx %d not in candidate list\"}\n",wantIdx); fflush(stdout); return 0; }
 auto& R=res[sel];
 printf("{\"mode\":\"runidx\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"rank\":%d,\"idx\":%d,\"ws\":%zu,\"fill\":\"%s\",\"dout\":\"%s\"}\n",
   fmtName(dt).c_str(),lay.c_str(),M,N,K,sel,hipblaslt_ext::getIndexFromAlgo(R.algo),(size_t)R.workspaceSize,fill.c_str(),hout?"half":"f32");
 fflush(stdout);
 auto st=P.run(&R.algo,gWs,std::max<size_t>(R.workspaceSize,1));
 if(st){ printf("{\"matmul_status\":%d}\n",(int)st); fflush(stdout); return 0; }
 printf("MATMUL_LAUNCHED\n"); fflush(stdout);
 auto sst=hipDeviceSynchronize();
 printf("MATMUL_DONE sync_status=%d\n",(int)sst); fflush(stdout);
 double ms=P.timeAlgo(&R.algo,gWs,std::max<size_t>(R.workspaceSize,1));
 double rel,mx,dm,zs; long nn,nc;
 bool ok=P.refCheck(&rel,&mx,&dm,&zs,&nn,&nc);
 printf("{\"timed_ms\":%.6f,\"ref_ok\":%s,\"rel_l2\":%.6g,\"max_abs\":%.6g,\"d_max\":%.6g,\"zero_share\":%.4f,\"nan_cnt\":%ld,\"n_checked\":%ld}\n",
   ms, ok?"true":"false", rel, mx, dm, zs, nn, nc);
 fflush(stdout);
 return 0; }

int main(int argc, char** argv){
 setenv("TENSILE_AUTO_GSU_ALGO","1",0);
 int ndev=0; hipGetDeviceCount(&ndev); int dev=-1; std::string devName;
 for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
  if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; devName=pr.name; break; } }
 if(dev<0){ fprintf(stderr,"RX 9070 XT not found\n"); return 3; }
 hipSetDevice(dev);
 if(hipblasLtCreate(&gH)){ fprintf(stderr,"hipblasLtCreate failed\n"); return 4; }
 if(hipMalloc(&gWs,MAXWS)){ fprintf(stderr,"ws alloc failed\n"); return 5; }
 std::vector<std::string> t; for(int i=1;i<argc;i++) t.push_back(argv[i]);
 printf("{\"device\":\"%s\"}\n", devName.c_str()); fflush(stdout);
 int rc=2;
 if(!t.empty()&&t[0]=="cands") rc=execCands(t);
 else if(!t.empty()&&t[0]=="wscurve") rc=execWscurve(t);
 else if(!t.empty()&&t[0]=="runidx") rc=execRunidx(t);
 else fprintf(stderr,"unknown mode\n");
 hipFree(gWs); hipblasLtDestroy(gH); return rc; }
'''


import os, subprocess, sys
HOME = os.path.expanduser('~')
DIR = os.path.join(HOME, 'why-phase')
os.makedirs(DIR, exist_ok=True)
SRC = os.path.join(DIR, 'whybench.cpp')
BIN = os.path.join(DIR, 'whybench')
with open(SRC, 'w') as f:
    f.write(CPP)
cmd = ['/opt/rocm/bin/hipcc', '-O2', '--offload-arch=gfx1201', SRC, '-o', BIN,
       '-lhipblaslt', '-I/opt/rocm/include']
r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
print('build rc', r.returncode, flush=True)
if r.returncode != 0:
    print(r.stderr[-3000:], flush=True)
print('DONE', flush=True)
