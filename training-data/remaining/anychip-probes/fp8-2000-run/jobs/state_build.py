#!/usr/bin/env python3
"""Session 7: assemble statebench.cpp on the PC from its own fp8bench.cpp +
the session-7 modes include, compile, smoke. Self-contained."""
import os, subprocess, sys, time
t0 = time.time()
def prog(m): print(f'[{time.time()-t0:6.1f}s] {m}', flush=True)
INC = r'''// ---------------- session-7 STATE modes (added to fp8bench base) ----------------
#include <functional>
#include <chrono>
static double timeCallMed(std::function<void()> fn){
  fn(); if(hipDeviceSynchronize()) return -1;
  fn(); if(hipDeviceSynchronize()) return -1;
  std::vector<double> ts;
  for(int r=0;r<3;r++){ hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a); fn(); hipEventRecord(b); if(hipDeviceSynchronize()){ hipEventDestroy(a); hipEventDestroy(b); return -1; }
    float t; hipEventElapsedTime(&t,a,b); ts.push_back(t); hipEventDestroy(a); hipEventDestroy(b); }
  std::sort(ts.begin(),ts.end()); return ts[1];
}
static bool getPickAlgo(Prob& P, uint64_t wsB, hipblasLtMatmulHeuristicResult_t* out, size_t* outWs, int* idx){
  std::vector<hipblasLtMatmulHeuristicResult_t> res(16); int nres=0;
  if(P.heuristic(wsB,16,res.data(),&nres)||nres<1) return false;
  *out=res[0]; *outWs=res[0].workspaceSize; *idx=hipblaslt_ext::getIndexFromAlgo(res[0].algo); return true;
}
static hipblasStatus_t runOn(Prob& P, const hipblasLtMatmulHeuristicResult_t* hr, void* ws, size_t wsSize, hipStream_t st){
  return hipblasLtMatmul(P.H,P.op,&P.alpha,P.dA,P.la,P.dB,P.lb,&P.beta,P.dD,P.lc,P.dD,P.lc,&hr->algo,ws,wsSize,st);
}
static std::vector<float> grabD(Prob& P){
  hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost);
  std::vector<float> v(P.dPer);
  for(size_t o=0;o<P.dPer;o++) v[o]=P.getD((long)(o%P.M),(long)(o/P.M));
  return v;
}
static double relDiff(const std::vector<float>& a, const std::vector<float>& b, bool* bitEq){
  double se=0, sr=0; bool eq=true;
  for(size_t i=0;i<a.size();i++){ if(a[i]!=b[i]) eq=false; double d=(double)a[i]-(double)b[i]; se+=d*d; sr+=(double)b[i]*b[i]; }
  *bitEq=eq; return sr>0? std::sqrt(se/sr) : (se>0? 1e30 : 0.0);
}
static void jhdr(const char* mode, Prob& P){
  printf("{\"mode\":\"%s\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld", mode, fmtName(P.dt).c_str(), P.lay.c_str(), P.M, P.N, P.K);
}
static int initOrErr(const char* mode, Prob& P, DT dt, const std::string& lay, long M, long N, long K, hipblasLtHandle_t h){
  int rc=P.init(h,dt,lay,M,N,K);
  if(rc){ printf("{\"mode\":\"%s\",\"fmt\":\"%s\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,\"error\":\"init rc=%d\"}\n",
    mode, fmtName(dt).c_str(), lay.c_str(), M,N,K,rc); fflush(stdout); }
  return rc;
}

// heur: candidate list with workspace sizes at a ws cap
static int execHeur(DT dt, const std::string& lay, long M, long N, long K, uint64_t wsMB){
  Prob P; if(initOrErr("heur",P,dt,lay,M,N,K,gH)) return 0;
  std::vector<hipblasLtMatmulHeuristicResult_t> res(16); int nres=0;
  int rc=P.heuristic(wsMB<<20,16,res.data(),&nres);
  jhdr("heur",P);
  printf(",\"ws_cap_mb\":%llu,\"heuristic_rc\":%d,\"n_candidates\":%d,\"candidates\":[", (unsigned long long)wsMB, rc, nres);
  for(int i=0;i<nres;i++) printf("%s{\"rank\":%d,\"index\":%d,\"workspace\":%zu,\"state\":%d}", i?",":"", i,
    hipblaslt_ext::getIndexFromAlgo(res[i].algo), res[i].workspaceSize, (int)res[i].state);
  printf("]}\n"); fflush(stdout); return 0;
}

// batchws: strided batched GEMM with a workspace cap (pref + run size)
static int execBatchws(DT dt, const std::string& lay, long M, long N, long K, long B, uint64_t wsMB){
  Prob P; if(initOrErr("batchws",P,dt,lay,M,N,K,gH)) return 0;
  size_t aB=(size_t)B*P.aPer*P.esz, bB=(size_t)B*P.bPer*P.esz, dBytes=(size_t)B*P.dPer*P.dEsz;
  if((double)aB+bB+dBytes > 13.0*1073741824.0){ jhdr("batchws",P); printf(",\"B\":%ld,\"error\":\"too big\"}\n",B); fflush(stdout); return 0; }
  void* dAb=nullptr; void* dBb=nullptr; void* dDb=nullptr;
  if(hipMalloc(&dAb,aB)||hipMalloc(&dBb,bB)||hipMalloc(&dDb,dBytes)){ jhdr("batchws",P); printf(",\"B\":%ld,\"error\":\"alloc failed\"}\n",B); fflush(stdout); return 0; }
  for(long b=0;b<B;b++){
    hipMemcpy((unsigned char*)dAb+(size_t)b*P.aPer*P.esz, P.dA, (size_t)P.aPer*P.esz, hipMemcpyDeviceToDevice);
    hipMemcpy((unsigned char*)dBb+(size_t)b*P.bPer*P.esz, P.dB, (size_t)P.bPer*P.esz, hipMemcpyDeviceToDevice);
  }
  hipblasLtMatrixLayout_t la2=nullptr,lb2=nullptr,lc2=nullptr;
  auto mk=[&](hipblasLtMatrixLayout_t* out, hipDataType t, long r, long c, long ld, int64_t stride)->int{
    if(hipblasLtMatrixLayoutCreate(out,t,r,c,ld)) return 1;
    int64_t bc=B;
    if(hipblasLtMatrixLayoutSetAttribute(*out,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc))) return 2;
    if(hipblasLtMatrixLayoutSetAttribute(*out,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride,sizeof(stride))) return 3;
    return 0; };
  int mrc = mk(&la2,P.T,P.aR,P.aC,P.aLd,(int64_t)P.aPer) || mk(&lb2,P.T,P.bR,P.bC,P.bLd,(int64_t)P.bPer) || mk(&lc2,P.DT_,M,N,M,(int64_t)P.dPer);
  if(mrc){ jhdr("batchws",P); printf(",\"B\":%ld,\"error\":\"layout rc=%d\"}\n",B,mrc); fflush(stdout); return 0; }
  hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
  uint64_t wsB=wsMB<<20; hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsB,sizeof(wsB));
  std::vector<hipblasLtMatmulHeuristicResult_t> res(16); int nres=0;
  auto hst=hipblasLtMatmulAlgoGetHeuristic(gH,P.op,la2,lb2,lc2,lc2,pref,16,res.data(),&nres);
  hipblasLtMatmulPreferenceDestroy(pref);
  if(hst||!nres){ jhdr("batchws",P); printf(",\"B\":%ld,\"ws_cap_mb\":%llu,\"error\":\"heuristic st=%d n=%d\"}\n",B,(unsigned long long)wsMB,(int)hst,nres); fflush(stdout); return 0; }
  int idx=hipblaslt_ext::getIndexFromAlgo(res[0].algo); size_t need=res[0].workspaceSize;
  size_t runWs = std::min<size_t>((size_t)wsB, MAXWS);
  double ms=-1; int runSt=-999;
  if(need<=MAXWS){
    auto runB=[&](){ return hipblasLtMatmul(gH,P.op,&P.alpha,dAb,la2,dBb,lb2,&P.beta,dDb,lc2,dDb,lc2,&res[0].algo,gWs,runWs,0); };
    runSt=(int)runB(); if(!runSt) runSt=(int)hipDeviceSynchronize();
    if(!runSt) ms=timeCallMed([&](){ runB(); });
  }
  double rel=-1,mx=-1; long nc=0; bool sm=false;
  if(ms>0){ hipMemcpy(P.sD.data(),dDb,P.sD.size(),hipMemcpyDeviceToHost); checkGivenD(P,&rel,&mx,&nc,&sm); }
  jhdr("batchws",P);
  printf(",\"B\":%ld,\"ws_cap_mb\":%llu,\"n_candidates\":%d,\"pick_index\":%d,\"pick_workspace\":%zu,\"run_status\":%d,"
         "\"batch_ms\":%.6f,\"per_gemm_us\":%.4f,\"rel_l2\":%.6g,\"max_abs_err\":%.6g}\n",
    B,(unsigned long long)wsMB,nres,idx,need,runSt,ms, ms>0?ms*1000.0/B:-1, rel, mx);
  fflush(stdout);
  hipblasLtMatrixLayoutDestroy(la2); hipblasLtMatrixLayoutDestroy(lb2); hipblasLtMatrixLayoutDestroy(lc2);
  hipFree(dAb); hipFree(dBb); hipFree(dDb); return 0;
}

// wsmin: reported workspace vs minimum usable
static int execWsmin(DT dt, const std::string& lay, long M, long N, long K){
  Prob P; if(initOrErr("wsmin",P,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t algo; size_t W0=0; int idx=-1;
  if(!getPickAlgo(P,256ull<<20,&algo,&W0,&idx)){ jhdr("wsmin",P); printf(",\"error\":\"no pick at 256MB\"}\n"); fflush(stdout); return 0; }
  int idxBelow=-2; size_t wsBelow=0;
  if(W0>0){ hipblasLtMatmulHeuristicResult_t a2; size_t w2=0; int i2=-1;
    if(getPickAlgo(P,(uint64_t)(W0-1),&a2,&w2,&i2)){ idxBelow=i2; wsBelow=w2; } else idxBelow=-1; }
  int stExact=-999, stUnder=-999;
  if(W0>0){
    void* buf=nullptr;
    if(!hipMalloc(&buf,W0)){ stExact=(int)runOn(P,&algo,buf,W0,0); if(!stExact) stExact=(int)hipDeviceSynchronize(); hipFree(buf); }
    if(W0>=8192){ size_t un=W0-4096; void* buf2=nullptr;
      if(!hipMalloc(&buf2,un)){ stUnder=(int)runOn(P,&algo,buf2,un,0); if(!stUnder) stUnder=(int)hipDeviceSynchronize(); hipFree(buf2); } }
  } else { // pick needs no workspace: run with null ws, size 0
    stExact=(int)runOn(P,&algo,nullptr,0,0); if(!stExact) stExact=(int)hipDeviceSynchronize();
  }
  jhdr("wsmin",P);
  printf(",\"pick_index\":%d,\"reported_ws\":%zu,\"pick_below_reported\":%d,\"ws_of_pick_below\":%zu,"
         "\"run_exact_status\":%d,\"run_under_status\":%d}\n", idx, W0, idxBelow, wsBelow, stExact, stUnder);
  fflush(stdout); return 0;
}

// wsdirty: zero | nan | rand | prev workspace contents vs zeroed reference
static int execWsdirty(DT dt, const std::string& lay, long M, long N, long K, const std::string& arm){
  Prob P; if(initOrErr("wsdirty",P,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t algo; size_t W0=0; int idx=-1;
  if(!getPickAlgo(P,256ull<<20,&algo,&W0,&idx)){ jhdr("wsdirty",P); printf(",\"error\":\"no pick\"}\n"); fflush(stdout); return 0; }
  size_t wsUse = std::max<size_t>(W0, 1);
  void* ws=nullptr; if(hipMalloc(&ws, wsUse + (64ull<<20))){ jhdr("wsdirty",P); printf(",\"error\":\"ws alloc\"}\n"); fflush(stdout); return 0; }
  // reference: zeroed ws
  hipMemset(ws,0,wsUse); if(runOn(P,&algo,ws,wsUse,0)||hipDeviceSynchronize()){ jhdr("wsdirty",P); printf(",\"error\":\"ref run\"}\n"); fflush(stdout); return 0; }
  std::vector<float> ref = grabD(P);
  double relRef=-1,mxRef=-1; long nc=0; bool sm=false; checkGivenD(P,&relRef,&mxRef,&nc,&sm);
  // arm fill
  if(arm=="nan"){ std::vector<unsigned char> pat(1<<20, 0x7f); for(size_t off=0; off<wsUse+(64ull<<20); off += (1<<20)) hipMemcpy((unsigned char*)ws+off, pat.data(), std::min<size_t>(1<<20, wsUse+(64ull<<20)-off), hipMemcpyHostToDevice); }
  else if(arm=="rand"){ std::vector<unsigned char> pat(1<<20); Lcg g(12345); for(size_t i=0;i<pat.size();i++) pat[i]=(unsigned char)(g.next()&0xff);
    for(size_t off=0; off<wsUse+(64ull<<20); off += (1<<20)) hipMemcpy((unsigned char*)ws+off, pat.data(), std::min<size_t>(1<<20, wsUse+(64ull<<20)-off), hipMemcpyHostToDevice); }
  else if(arm=="prev"){ Prob Q; long M2=M/2>0?M/2:1, N2=N*2;
    if(!Q.init(gH,dt,lay,M2,N2,K)){ hipblasLtMatmulHeuristicResult_t qa; size_t qw=0; int qi=-1;
      if(getPickAlgo(Q,256ull<<20,&qa,&qw,&qi)){ runOn(Q,&qa,ws,wsUse+(64ull<<20),0); hipDeviceSynchronize(); } } }
  int st=(int)runOn(P,&algo,ws,wsUse,0); if(!st) st=(int)hipDeviceSynchronize();
  std::vector<float> got = grabD(P);
  bool eq=false; double rd = relDiff(got, ref, &eq);
  double rel=-1,mx=-1; checkGivenD(P,&rel,&mx,&nc,&sm);
  jhdr("wsdirty",P);
  printf(",\"arm\":\"%s\",\"pick_index\":%d,\"reported_ws\":%zu,\"run_status\":%d,\"rel_vs_zeroed\":%.6g,\"bitwise_equal\":%s,"
         "\"rel_vs_ref64\":%.6g,\"zeroed_rel_vs_ref64\":%.6g}\n", arm.c_str(), idx, W0, st, rd, eq?"true":"false", rel, relRef);
  fflush(stdout); hipFree(ws); return 0;
}

// wscanary: writes beyond the declared workspace size?
static int execWscanary(DT dt, const std::string& lay, long M, long N, long K){
  Prob P; if(initOrErr("wscanary",P,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t algo; size_t W0=0; int idx=-1;
  if(!getPickAlgo(P,256ull<<20,&algo,&W0,&idx)){ jhdr("wscanary",P); printf(",\"error\":\"no pick\"}\n"); fflush(stdout); return 0; }
  const size_t CAN = 1ull<<20;
  void* buf=nullptr; if(hipMalloc(&buf, W0 + CAN)){ jhdr("wscanary",P); printf(",\"error\":\"alloc\"}\n"); fflush(stdout); return 0; }
  hipMemset((unsigned char*)buf + W0, 0xAB, CAN);
  int st=(int)runOn(P,&algo,buf,W0,0); if(!st) st=(int)hipDeviceSynchronize();
  std::vector<unsigned char> tail(CAN);
  hipMemcpy(tail.data(), (unsigned char*)buf + W0, CAN, hipMemcpyDeviceToHost);
  long changed=0; long first=-1;
  for(size_t i=0;i<CAN;i++) if(tail[i]!=0xAB){ changed++; if(first<0) first=(long)i; }
  jhdr("wscanary",P);
  printf(",\"pick_index\":%d,\"reported_ws\":%zu,\"run_status\":%d,\"canary_bytes_changed\":%ld,\"first_change_offset\":%ld}\n",
    idx, W0, st, changed, first);
  fflush(stdout); hipFree(buf); return 0;
}

// wsstreams: two same-shape GEMMs, two streams, shared vs separate workspace
static int execWsstreams(DT dt, const std::string& lay, long M, long N, long K, const std::string& mode){
  Prob P1, P2;
  if(initOrErr("wsstreams",P1,dt,lay,M,N,K,gH)) return 0;
  if(initOrErr("wsstreams",P2,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t a1, a2; size_t w1=0, w2=0; int i1=-1, i2=-1;
  if(!getPickAlgo(P1,256ull<<20,&a1,&w1,&i1)||!getPickAlgo(P2,256ull<<20,&a2,&w2,&i2)){
    jhdr("wsstreams",P1); printf(",\"error\":\"no pick\"}\n"); fflush(stdout); return 0; }
  size_t wsUse = std::max(w1,w2); if(wsUse==0) wsUse=4096;
  void* wsA=nullptr; void* wsB=nullptr;
  hipMalloc(&wsA, wsUse); hipMalloc(&wsB, wsUse);
  hipStream_t s1, s2; hipStreamCreate(&s1); hipStreamCreate(&s2);
  // solo references
  runOn(P1,&a1,wsA,wsUse,0); hipDeviceSynchronize(); std::vector<float> solo1 = grabD(P1);
  runOn(P2,&a2,wsB,wsUse,0); hipDeviceSynchronize(); std::vector<float> solo2 = grabD(P2);
  void* ws1 = (mode=="shared")? wsA : wsA;
  void* ws2 = (mode=="shared")? wsA : wsB;
  hipEvent_t e0, e1a, e1b; hipEventCreate(&e0); hipEventCreate(&e1a); hipEventCreate(&e1b);
  hipEventRecord(e0, s1);
  runOn(P1,&a1,ws1,wsUse,s1); runOn(P2,&a2,ws2,wsUse,s2);
  hipEventRecord(e1a, s1); hipEventRecord(e1b, s2);
  hipStreamSynchronize(s1); hipStreamSynchronize(s2);
  float wA=-1, wB=-1; hipEventElapsedTime(&wA, e0, e1a); hipEventElapsedTime(&wB, e0, e1b);
  float wallMs = std::max(wA, wB);
  std::vector<float> c1 = grabD(P1), c2 = grabD(P2);
  bool eq1=false, eq2=false; double r1=relDiff(c1,solo1,&eq1), r2=relDiff(c2,solo2,&eq2);
  double soloMs = timeCallMed([&](){ runOn(P1,&a1,wsA,wsUse,0); }) + timeCallMed([&](){ runOn(P2,&a2,wsB,wsUse,0); });
  jhdr("wsstreams",P1);
  printf(",\"mode\":\"%s\",\"pick1\":%d,\"pick2\":%d,\"rel_stream1_vs_solo\":%.6g,\"bitwise1\":%s,\"rel_stream2_vs_solo\":%.6g,\"bitwise2\":%s,"
         "\"conc_wall_ms\":%.6f,\"sum_solo_ms\":%.6f}\n",
    mode.c_str(), i1, i2, r1, eq1?"true":"false", r2, eq2?"true":"false", wallMs, soloMs);
  fflush(stdout);
  hipStreamDestroy(s1); hipStreamDestroy(s2); hipFree(wsA); hipFree(wsB); return 0;
}

// wsstreamsmix: FP8 + BF16 concurrent on one shared workspace
static int execWsstreamsmix(DT dt2, const std::string& lay, long M, long N, long K){
  Prob P1, P2;
  if(initOrErr("wsstreamsmix",P1,DT::E4M3,lay,M,N,K,gH)) return 0;
  if(initOrErr("wsstreamsmix",P2,DT::BF16,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t a1, a2; size_t w1=0, w2=0; int i1=-1, i2=-1;
  if(!getPickAlgo(P1,256ull<<20,&a1,&w1,&i1)||!getPickAlgo(P2,256ull<<20,&a2,&w2,&i2)){
    printf("{\"mode\":\"wsstreamsmix\",\"error\":\"no pick\"}\n"); fflush(stdout); return 0; }
  size_t wsUse = std::max(w1,w2); if(wsUse==0) wsUse=4096;
  void* wsA=nullptr; hipMalloc(&wsA, wsUse);
  hipStream_t s1, s2; hipStreamCreate(&s1); hipStreamCreate(&s2);
  runOn(P1,&a1,wsA,wsUse,0); hipDeviceSynchronize(); std::vector<float> solo1 = grabD(P1);
  runOn(P2,&a2,wsA,wsUse,0); hipDeviceSynchronize(); std::vector<float> solo2 = grabD(P2);
  runOn(P1,&a1,wsA,wsUse,s1); runOn(P2,&a2,wsA,wsUse,s2);
  hipStreamSynchronize(s1); hipStreamSynchronize(s2);
  std::vector<float> c1 = grabD(P1), c2 = grabD(P2);
  bool eq1=false, eq2=false; double r1=relDiff(c1,solo1,&eq1), r2=relDiff(c2,solo2,&eq2);
  printf("{\"mode\":\"wsstreamsmix\",\"fmt\":\"e4m3+bf16\",\"layout\":\"%s\",\"M\":%ld,\"N\":%ld,\"K\":%ld,"
         "\"pick_fp8\":%d,\"pick_bf16\":%d,\"rel_fp8_vs_solo\":%.6g,\"bitwise_fp8\":%s,\"rel_bf16_vs_solo\":%.6g,\"bitwise_bf16\":%s}\n",
    lay.c_str(), M, N, K, i1, i2, r1, eq1?"true":"false", r2, eq2?"true":"false");
  fflush(stdout);
  hipStreamDestroy(s1); hipStreamDestroy(s2); hipFree(wsA); return 0;
}

// handles: second handle warm state, destroy/recreate
static int execHandles(DT dt, const std::string& lay, long M, long N, long K){
  auto firstCallMs=[&](Prob& P, hipblasLtMatmulHeuristicResult_t& algo)->double{
    hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a); hipblasStatus_t st=runOn(P,&algo,gWs,MAXWS,0); hipEventRecord(b);
    hipDeviceSynchronize(); float t=-1; if(!st) hipEventElapsedTime(&t,a,b);
    hipEventDestroy(a); hipEventDestroy(b); return t; };
  Prob A; if(initOrErr("handles",A,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t aa; size_t aw=0; int ai=-1; getPickAlgo(A,256ull<<20,&aa,&aw,&ai);
  double aFirst = firstCallMs(A, aa);
  double aSteady = A.timeAlgo(&aa.algo,gWs,MAXWS,0,0);
  hipblasLtHandle_t H2=nullptr; hipblasLtCreate(&H2);
  Prob B; int rcB=B.init(H2,dt,lay,M,N,K);
  hipblasLtMatmulHeuristicResult_t ab; size_t bw=0; int bi=-1; double bFirst=-1, bSteady=-1;
  if(!rcB){ getPickAlgo(B,256ull<<20,&ab,&bw,&bi); bFirst=firstCallMs(B,ab); bSteady=B.timeAlgo(&ab.algo,gWs,MAXWS,0,0); }
  // alternating single runs
  std::vector<double> altA, altB;
  for(int r=0;r<6;r++){ altA.push_back(firstCallMs(A,aa)); if(!rcB) altB.push_back(firstCallMs(B,ab)); }
  hipblasLtDestroy(H2);
  hipblasLtHandle_t H3=nullptr; hipblasLtCreate(&H3);
  Prob C; int rcC=C.init(H3,dt,lay,M,N,K);
  hipblasLtMatmulHeuristicResult_t ac; size_t cw=0; int ci=-1; double cFirst=-1;
  if(!rcC){ getPickAlgo(C,256ull<<20,&ac,&cw,&ci); cFirst=firstCallMs(C,ac); }
  hipblasLtDestroy(H3);
  auto med=[&](std::vector<double> v){ if(v.empty()) return -1.0; std::sort(v.begin(),v.end()); return v[v.size()/2]; };
  jhdr("handles",A);
  printf(",\"pick_h1\":%d,\"first_h1_ms\":%.6f,\"steady_h1_ms\":%.6f,\"pick_h2\":%d,\"first_h2_ms\":%.6f,\"steady_h2_ms\":%.6f,"
         "\"alt_h1_ms\":%.6f,\"alt_h2_ms\":%.6f,\"pick_h3_recreated\":%d,\"first_h3_ms\":%.6f}\n",
    ai, aFirst, aSteady, bi, bFirst, bSteady, med(altA), med(altB), ci, cFirst);
  fflush(stdout); return 0;
}

// reset: warm state across hipDeviceReset (own post-reset handle/ws; gWs/gH stale after)
static int execReset(DT dt, const std::string& lay, long M, long N, long K){
  Prob A; if(initOrErr("reset",A,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t aa; size_t aw=0; int ai=-1; getPickAlgo(A,256ull<<20,&aa,&aw,&ai);
  double steadyPre = A.timeAlgo(&aa.algo,gWs,MAXWS,0,0);
  auto wall0 = std::chrono::steady_clock::now();
  int rst = (int)hipDeviceReset();
  // re-select the 9070 XT by name
  int ndev=0; hipGetDeviceCount(&ndev); int dev=-1;
  for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
    if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; break; } }
  int setRc = dev>=0 ? (int)hipSetDevice(dev) : -1;
  hipblasLtHandle_t H2=nullptr; int crRc = dev>=0 ? (int)hipblasLtCreate(&H2) : -1;
  void* ws2=nullptr; int alRc = dev>=0 ? (int)hipMalloc(&ws2, MAXWS) : -1;
  double firstPost=-1, steadyPost=-1; int bi=-1;
  if(dev>=0 && !crRc && !alRc){
    Prob B; int rcB=B.init(H2,dt,lay,M,N,K);
    if(!rcB){ hipblasLtMatmulHeuristicResult_t ab; size_t bw=0;
      auto t1 = std::chrono::steady_clock::now();
      if(getPickAlgo(B,256ull<<20,&ab,&bw,&bi)){
        hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
        hipEventRecord(a); hipblasStatus_t st=runOn(B,&ab,ws2,MAXWS,0); hipEventRecord(b);
        hipDeviceSynchronize(); float t=-1; if(!st) hipEventElapsedTime(&t,a,b);
        hipEventDestroy(a); hipEventDestroy(b);
        firstPost = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t1).count();
        (void)t; steadyPost = B.timeAlgo(&ab.algo,ws2,MAXWS,0,0);
      } }
  }
  double wallResetMs = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall0).count();
  jhdr("reset",A);
  printf(",\"pick_pre\":%d,\"steady_pre_ms\":%.6f,\"reset_status\":%d,\"set_device_status\":%d,\"recreate_status\":%d,\"ws_alloc_status\":%d,"
         "\"pick_post\":%d,\"first_post_heur_plus_run_ms\":%.3f,\"steady_post_ms\":%.6f,\"reset_wall_ms\":%.3f}\n",
    ai, steadyPre, rst, setRc, crRc, alRc, bi, firstPost, steadyPost, wallResetMs);
  fflush(stdout);
  if(ws2) hipFree(ws2); if(H2) hipblasLtDestroy(H2);
  return 0;
}

// capture: HIP graph capture of a matmul in a given capture mode / ws cap
static int execCapture(DT dt, const std::string& lay, long M, long N, long K, const std::string& capmode, uint64_t wsMB){
  Prob P; if(initOrErr("capture",P,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t algo; size_t W0=0; int idx=-1;
  if(!getPickAlgo(P,wsMB<<20,&algo,&W0,&idx)){
    jhdr("capture",P); printf(",\"capmode\":\"%s\",\"ws_cap_mb\":%llu,\"error\":\"no pick at this ws cap\"}\n",
      capmode.c_str(), (unsigned long long)wsMB); fflush(stdout); return 0; }
  hipStream_t st; hipStreamCreate(&st);
  hipStreamCaptureMode cm = capmode=="thread" ? hipStreamCaptureModeThreadLocal :
                            capmode=="relaxed" ? hipStreamCaptureModeRelaxed : hipStreamCaptureModeGlobal;
  int bRc=(int)hipStreamBeginCapture(st, cm);
  int mRc=-999;
  if(!bRc){ mRc=(int)runOn(P,&algo,gWs,MAXWS,st); }
  hipGraph_t graph=nullptr; int eRc=(int)hipStreamEndCapture(st, &graph);
  int iRc=-999, lRc=-999; double replayMs=-1, relReplay=-1; long nNodes=-1;
  hipGraphExec_t exec=nullptr;
  if(!eRc && graph){
    size_t nn=0; if(!hipGraphGetNodes(graph,nullptr,&nn)) nNodes=(long)nn;
    iRc=(int)hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if(!iRc && exec){
      lRc=(int)hipGraphLaunch(exec, st); if(!lRc) lRc=(int)hipStreamSynchronize(st);
      if(!lRc){ hipMemcpy(P.sD.data(),P.dD,P.sD.size(),hipMemcpyDeviceToHost);
        double mx; long nc; bool sm; checkGivenD(P,&relReplay,&mx,&nc,&sm); }
      replayMs = timeCallMed([&](){ hipGraphLaunch(exec, st); hipStreamSynchronize(st); });
    }
  }
  double directMs = P.timeAlgo(&algo.algo,gWs,MAXWS,0,0);
  jhdr("capture",P);
  printf(",\"capmode\":\"%s\",\"ws_cap_mb\":%llu,\"pick_index\":%d,\"begin_status\":%d,\"matmul_status\":%d,\"end_status\":%d,"
         "\"n_nodes\":%ld,\"instantiate_status\":%d,\"launch_status\":%d,\"replay_rel_l2\":%.6g,\"replay_ms\":%.6f,\"direct_ms\":%.6f}\n",
    capmode.c_str(), (unsigned long long)wsMB, idx, bRc, mRc, eRc, nNodes, iRc, lRc, relReplay, replayMs, directMs);
  fflush(stdout);
  if(exec) hipGraphExecDestroy(exec); if(graph) hipGraphDestroy(graph); hipStreamDestroy(st); return 0;
}

// gnode: can a captured graph's kernel node be re-pointed at a new output?
static int execGnode(DT dt, const std::string& lay, long M, long N, long K){
  Prob P; if(initOrErr("gnode",P,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t algo; size_t W0=0; int idx=-1;
  if(!getPickAlgo(P,256ull<<20,&algo,&W0,&idx)){ jhdr("gnode",P); printf(",\"error\":\"no pick\"}\n"); fflush(stdout); return 0; }
  hipStream_t st; hipStreamCreate(&st);
  int bRc=(int)hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
  int mRc = !bRc ? (int)runOn(P,&algo,gWs,MAXWS,st) : -999;
  hipGraph_t graph=nullptr; int eRc=(int)hipStreamEndCapture(st, &graph);
  hipGraphExec_t exec=nullptr; int iRc=-999;
  long nNodes=-1, nKernel=-1, foundArg=-2; int setRc=-999; double relNew=-1; bool landedNew=false, origTouched=true;
  long cntNull = -1, cntRoot = -1;
  hipGraphNode_t hitNode=nullptr; hipKernelNodeParams hitKp; memset(&hitKp,0,sizeof(hitKp));
  if(!eRc && graph){
    // enumeration attempts: count-only (nullptr), exact-size fetch, root nodes
    size_t nn0=0; if(!hipGraphGetNodes(graph, nullptr, &nn0)) cntNull=(long)nn0;
    size_t nnr=0; std::vector<hipGraphNode_t> roots(nn0?nn0:1);
    if(!hipGraphGetRootNodes(graph, roots.data(), &nnr)) cntRoot=(long)nnr;
    std::vector<hipGraphNode_t> nodes(nn0?nn0:1); size_t nn=0;
    if(nn0 && !hipGraphGetNodes(graph, nodes.data(), &nn)){ nNodes=(long)nn;
      nKernel=0;
      for(size_t ni=0; ni<nn && foundArg==-2; ni++){
        hipGraphNodeType ty; if(hipGraphNodeGetType(nodes[ni], &ty)) continue;
        if(ty!=hipGraphNodeTypeKernel) continue;
        nKernel++;
        hipKernelNodeParams kp; memset(&kp,0,sizeof(kp));
        if(hipGraphKernelNodeGetParams(nodes[ni], &kp)) continue;
        if(!kp.kernelParams) continue;
        // direct slots first, then one level into pointed-to structs
        for(int ai2=0; ai2<48 && foundArg==-2; ai2++){ void** pp=(void**)kp.kernelParams[ai2];
          if(!pp) continue;
          if(*pp==P.dD){ foundArg=ai2; hitNode=nodes[ni]; hitKp=kp; break; } }
        if(foundArg==-2) for(int ai2=0; ai2<48; ai2++){ void** pp=(void**)kp.kernelParams[ai2];
          if(!pp || !*pp) continue;
          void** inner=(void**)(*pp);
          for(int w=0; w<32; w++){ if(inner[w]==P.dD){ foundArg=1000+ai2*100+w; hitNode=nodes[ni]; hitKp=kp; break; } }
          if(foundArg!=-2) break; }
      }
    }
    iRc=(int)hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if(!iRc && exec && foundArg>=0 && foundArg<1000 && hitNode){
      void* dD2=nullptr; hipMalloc(&dD2, P.sD.size()); hipMemset(dD2, 0, P.sD.size());
      void** pp=(void**)hitKp.kernelParams[foundArg]; *pp=dD2;
      setRc=(int)hipGraphExecKernelNodeSetParams(exec, hitNode, &hitKp);
      if(!setRc){
        hipGraphLaunch(exec, st); hipStreamSynchronize(st);
        std::vector<unsigned char> tmp(P.sD.size());
        hipMemcpy(tmp.data(), dD2, tmp.size(), hipMemcpyDeviceToHost);
        bool any=false; for(auto c: tmp) if(c) { any=true; break; }
        landedNew=any;
        memcpy(P.sD.data(), tmp.data(), tmp.size());
        double mx; long nc; bool sm; checkGivenD(P,&relNew,&mx,&nc,&sm);
        std::vector<unsigned char> od(P.sD.size());
        hipMemcpy(od.data(), P.dD, od.size(), hipMemcpyDeviceToHost);
        origTouched=false; for(auto c: od) if(c) { origTouched=true; break; }
      }
      hipFree(dD2);
    }
  }
  jhdr("gnode",P);
  printf(",\"pick_index\":%d,\"begin_status\":%d,\"matmul_status\":%d,\"end_status\":%d,\"instantiate_status\":%d,"
         "\"n_nodes\":%ld,\"n_kernel_nodes\":%ld,\"d_arg_found_at\":%ld,\"set_params_status\":%d,\"landed_in_new\":%s,"
         "\"orig_output_touched\":%s,\"rel_new_output\":%.6g,\"count_nullptr\":%ld,\"count_root\":%ld}\n",
    idx, bRc, mRc, eRc, iRc, nNodes, nKernel, foundArg, setRc, landedNew?"true":"false", origTouched?"true":"false", relNew, cntNull, cntRoot);
  fflush(stdout);
  if(exec) hipGraphExecDestroy(exec); if(graph) hipGraphDestroy(graph); hipStreamDestroy(st); return 0;
}

// capturebatch: a BATCHED hipblasLt matmul inside HIP stream capture
static int execCapturebatch(DT dt, const std::string& lay, long M, long N, long K, long B){
  Prob P; if(initOrErr("capturebatch",P,dt,lay,M,N,K,gH)) return 0;
  size_t dBytes=(size_t)B*P.dPer*P.dEsz;
  void* dDb=nullptr; if(hipMalloc(&dDb,dBytes)){ jhdr("capturebatch",P); printf(",\"error\":\"D alloc\"}\n"); fflush(stdout); return 0; }
  hipMemset(dDb, 0, dBytes);
  hipblasLtMatrixLayout_t la2=nullptr,lb2=nullptr,lc2=nullptr;
  auto mk=[&](hipblasLtMatrixLayout_t* out, hipDataType t, long r, long c, long ld, int64_t stride)->int{
    if(hipblasLtMatrixLayoutCreate(out,t,r,c,ld)) return 1;
    int64_t bc=B;
    if(hipblasLtMatrixLayoutSetAttribute(*out,HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc))) return 2;
    if(hipblasLtMatrixLayoutSetAttribute(*out,HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride,sizeof(stride))) return 3;
    return 0; };
  int mrc = mk(&la2,P.T,P.aR,P.aC,P.aLd,0) || mk(&lb2,P.T,P.bR,P.bC,P.bLd,0) || mk(&lc2,P.DT_,M,N,M,(int64_t)P.dPer);
  hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
  uint64_t wsB=32ull<<20; hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsB,sizeof(wsB));
  std::vector<hipblasLtMatmulHeuristicResult_t> res(16); int nres=0;
  auto hst=hipblasLtMatmulAlgoGetHeuristic(gH,P.op,la2,lb2,lc2,lc2,pref,16,res.data(),&nres);
  hipblasLtMatmulPreferenceDestroy(pref);
  int idx = (!hst && nres) ? hipblaslt_ext::getIndexFromAlgo(res[0].algo) : -1;
  int bRc=-999, mRc=-999, eRc=-999, iRc=-999; long nNodes=-1; bool bitEq=false; double relCap=-1;
  if(idx>=0){
    // direct reference run (bcast A/B, full D)
    hipblasLtMatmul(gH,P.op,&P.alpha,P.dA,la2,P.dB,lb2,&P.beta,dDb,lc2,dDb,lc2,&res[0].algo,gWs,MAXWS,0);
    hipDeviceSynchronize();
    std::vector<unsigned char> ref(dBytes);
    hipMemcpy(ref.data(), dDb, dBytes, hipMemcpyDeviceToHost);
    hipMemset(dDb, 0, dBytes);
    hipStream_t st; hipStreamCreate(&st);
    bRc=(int)hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
    mRc = !bRc ? (int)hipblasLtMatmul(gH,P.op,&P.alpha,P.dA,la2,P.dB,lb2,&P.beta,dDb,lc2,dDb,lc2,&res[0].algo,gWs,MAXWS,st) : -999;
    hipGraph_t graph=nullptr; eRc=(int)hipStreamEndCapture(st, &graph);
    hipGraphExec_t exec=nullptr;
    if(!eRc && graph){
      size_t nn=0; if(!hipGraphGetNodes(graph,nullptr,&nn)) nNodes=(long)nn;
      iRc=(int)hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
      if(!iRc && exec){
        hipGraphLaunch(exec, st); hipStreamSynchronize(st);
        std::vector<unsigned char> got(dBytes);
        hipMemcpy(got.data(), dDb, dBytes, hipMemcpyDeviceToHost);
        bitEq = (got == ref);
        double num=0, den=0; size_t nf = dBytes/4;
        const float* rf=(const float*)ref.data(); const float* gf=(const float*)got.data();
        for(size_t i=0;i<nf;i++){ double d=(double)gf[i]-rf[i]; num+=d*d; den+=(double)rf[i]*rf[i]; }
        relCap = den>0 ? sqrt(num/den) : 0.0;
      }
      if(exec) hipGraphExecDestroy(exec);
      hipGraphDestroy(graph);
    }
    hipStreamDestroy(st);
  }
  jhdr("capturebatch",P);
  printf(",\"B\":%ld,\"pick_index\":%d,\"begin_status\":%d,\"matmul_status\":%d,\"end_status\":%d,"
         "\"instantiate_status\":%d,\"n_nodes\":%ld,\"replay_bitwise_vs_direct\":%s,\"replay_rel\":%.6g}\n",
    B, idx, bRc, mRc, eRc, iRc, nNodes, bitEq?"true":"false", relCap);
  fflush(stdout);
  if(la2)hipblasLtMatrixLayoutDestroy(la2); if(lb2)hipblasLtMatrixLayoutDestroy(lb2); if(lc2)hipblasLtMatrixLayoutDestroy(lc2);
  hipFree(dDb); return 0;
}

// wsalloc: shared persistent workspace vs fresh hipMalloc per call vs new buffer per call
static int execWsalloc(DT dt, const std::string& lay, long M, long N, long K){
  Prob P; if(initOrErr("wsalloc",P,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t algo; size_t W0=0; int idx=-1;
  if(!getPickAlgo(P,256ull<<20,&algo,&W0,&idx)){ jhdr("wsalloc",P); printf(",\"error\":\"no pick\"}\n"); fflush(stdout); return 0; }
  const int REPS=200;
  std::vector<void*> pool(8,nullptr);
  for(int i=0;i<8;i++) hipMalloc(&pool[i], MAXWS);
  auto bench=[&](int mode)->double{
    // mode 0: shared gWs; 1: hipMalloc+hipFree around every run; 2: rotating pre-allocated buffers (fresh address, no driver call)
    for(int i=0;i<10;i++){ void* w=gWs; if(mode==1){ hipMalloc(&w,MAXWS); } else if(mode==2){ w=pool[i%8]; } runOn(P,&algo,w,MAXWS,0); if(mode==1) hipFree(w); }
    hipDeviceSynchronize();
    auto w0=std::chrono::steady_clock::now();
    for(int i=0;i<REPS;i++){ void* w=gWs; if(mode==1){ hipMalloc(&w,MAXWS); } else if(mode==2){ w=pool[i%8]; } runOn(P,&algo,w,MAXWS,0); if(mode==1) hipFree(w); }
    hipDeviceSynchronize();
    double wallMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-w0).count();
    return wallMs/REPS;
  };
  double shared=bench(0), mallocEach=bench(1), newBuf=bench(2);
  jhdr("wsalloc",P);
  printf(",\"pick_index\":%d,\"reported_ws\":%zu,\"per_call_wall_ms_shared\":%.6f,\"per_call_wall_ms_malloc_each\":%.6f,"
         "\"per_call_wall_ms_new_buffer\":%.6f}\n", idx, W0, shared, mallocEach, newBuf);
  fflush(stdout); return 0;
}

// envflip: does changing an env var AFTER the library is loaded change the pick?
static int execEnvflip(DT dt, const std::string& lay, long M, long N, long K, const std::string& var, const std::string& val){
  Prob P; if(initOrErr("envflip",P,dt,lay,M,N,K,gH)) return 0;
  hipblasLtMatmulHeuristicResult_t a1, a2, a3; size_t w1=0, w2=0, w3=0; int i1=-1, i2=-1, i3=-1;
  bool ok1 = getPickAlgo(P,256ull<<20,&a1,&w1,&i1);
  setenv(var.c_str(), val.c_str(), 1);
  bool ok2 = getPickAlgo(P,256ull<<20,&a2,&w2,&i2);
  double ms2 = ok2 ? P.timeAlgo(&a2.algo, gWs, MAXWS, 0, 0) : -1;
  unsetenv(var.c_str());
  bool ok3 = getPickAlgo(P,256ull<<20,&a3,&w3,&i3);
  jhdr("envflip",P);
  printf(",\"var\":\"%s\",\"val\":\"%s\",\"pick_before\":%d,\"pick_after_set\":%d,\"pick_after_unset\":%d,"
         "\"ms_after_set\":%.6f,\"ok\":[%s,%s,%s]}\n",
    var.c_str(), val.c_str(), i1, i2, i3, ms2, ok1?"true":"false", ok2?"true":"false", ok3?"true":"false");
  fflush(stdout); return 0;
}

// wsplace: workspace buffer placement relative to data buffers
static int execWsplace(DT dt, const std::string& lay, long M, long N, long K, const std::string& order){
  void* dummy=nullptr;
  if(order=="wsfirst") hipMalloc(&dummy, 32ull<<20);
  Prob P; if(initOrErr("wsplace",P,dt,lay,M,N,K,gH)) return 0;
  if(order!="wsfirst") hipMalloc(&dummy, 32ull<<20);
  hipblasLtMatmulHeuristicResult_t algo; size_t W0=0; int idx=-1;
  if(!getPickAlgo(P,256ull<<20,&algo,&W0,&idx)){ jhdr("wsplace",P); printf(",\"error\":\"no pick\"}\n"); fflush(stdout); return 0; }
  double ms = P.timeAlgo(&algo.algo, dummy, 32ull<<20, 0, 0);
  jhdr("wsplace",P);
  printf(",\"order\":\"%s\",\"pick_index\":%d,\"ms\":%.6f,\"addr_ws\":%llu,\"addr_a\":%llu,\"addr_b\":%llu,\"addr_d\":%llu,"
         "\"ws_below_all_data\":%s}\n",
    order.c_str(), idx, ms,
    (unsigned long long)(uintptr_t)dummy, (unsigned long long)(uintptr_t)P.dA,
    (unsigned long long)(uintptr_t)P.dB, (unsigned long long)(uintptr_t)P.dD,
    ((uintptr_t)dummy < (uintptr_t)P.dA && (uintptr_t)dummy < (uintptr_t)P.dB && (uintptr_t)dummy < (uintptr_t)P.dD)?"true":"false");
  fflush(stdout); if(dummy) hipFree(dummy); return 0;
}

// firstpick: heuristic+first-run wall time vs steady event time, in-process
static int execFirstpick(DT dt, const std::string& lay, long M, long N, long K){
  Prob P; if(initOrErr("firstpick",P,dt,lay,M,N,K,gH)) return 0;
  auto t0 = std::chrono::steady_clock::now();
  hipblasLtMatmulHeuristicResult_t algo; size_t W0=0; int idx=-1;
  bool ok = getPickAlgo(P,256ull<<20,&algo,&W0,&idx);
  double heurMs = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
  double firstMs=-1;
  if(ok){ hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
    auto t1 = std::chrono::steady_clock::now();
    hipEventRecord(a); hipblasStatus_t st=runOn(P,&algo,gWs,MAXWS,0); hipEventRecord(b);
    hipDeviceSynchronize(); float t=-1; if(!st) hipEventElapsedTime(&t,a,b);
    hipEventDestroy(a); hipEventDestroy(b);
    double wallMs = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t1).count();
    firstMs = wallMs; (void)t; }
  double steady = ok ? P.timeAlgo(&algo.algo,gWs,MAXWS,0,0) : -1;
  jhdr("firstpick",P);
  printf(",\"pick_index\":%d,\"heuristic_wall_ms\":%.3f,\"first_run_wall_ms\":%.3f,\"steady_ms\":%.6f}\n", idx, heurMs, firstMs, steady);
  fflush(stdout); return 0;
}
'''
DISPATCH_ADD = r'''
 if(mode=="heur"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   uint64_t wsMB = n>5?(uint64_t)atol(a[5]):32; return execHeur(dt,lay,M,N,K,wsMB); }
 if(mode=="batchws"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   long B = n>5?atol(a[5]):1; uint64_t wsMB = n>6?(uint64_t)atol(a[6]):32; return execBatchws(dt,lay,M,N,K,B,wsMB); }
 if(mode=="wsmin"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execWsmin(dt,lay,M,N,K); }
 if(mode=="wsdirty"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string arm = n>5?a[5]:"nan"; return execWsdirty(dt,lay,M,N,K,arm); }
 if(mode=="wscanary"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execWscanary(dt,lay,M,N,K); }
 if(mode=="wsstreams"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string m = n>5?a[5]:"shared"; return execWsstreams(dt,lay,M,N,K,m); }
 if(mode=="wsstreamsmix"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execWsstreamsmix(dt,lay,M,N,K); }
 if(mode=="handles"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execHandles(dt,lay,M,N,K); }
 if(mode=="reset"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execReset(dt,lay,M,N,K); }
 if(mode=="capture"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string cm = n>5?a[5]:"global"; uint64_t wsMB = n>6?(uint64_t)atol(a[6]):32; return execCapture(dt,lay,M,N,K,cm,wsMB); }
 if(mode=="gnode"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execGnode(dt,lay,M,N,K); }
 if(mode=="wsplace"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string o = n>5?a[5]:"wsfirst"; return execWsplace(dt,lay,M,N,K,o); }
 if(mode=="firstpick"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execFirstpick(dt,lay,M,N,K); }
 if(mode=="envflip"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string var = n>5?a[5]:""; std::string val = n>6?a[6]:""; return execEnvflip(dt,lay,M,N,K,var,val); }
 if(mode=="capturebatch"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   long B = n>5?atol(a[5]):8; return execCapturebatch(dt,lay,M,N,K,B); }
 if(mode=="wsalloc"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execWsalloc(dt,lay,M,N,K); }
'''
src = open(os.path.expanduser('~/fp8-hammer/fp8bench.cpp')).read()
marker = '// ---------------- dispatch ----------------'
assert marker in src
src = src.replace(marker, INC + '\n' + marker, 1)
anchor = ' if(mode=="degen")'
assert anchor in src
src = src.replace(anchor, DISPATCH_ADD + anchor, 1)
DIR = os.path.expanduser('~/fp8-state'); os.makedirs(DIR, exist_ok=True)
open(f'{DIR}/statebench.cpp', 'w').write(src)
prog(f'assembled statebench.cpp: {len(src)} bytes')
cmd = f'/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o {DIR}/statebench {DIR}/statebench.cpp -lhipblaslt -lamdhip64'
r = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, timeout=1200)
prog(f'compile rc={r.returncode}')
if r.returncode:
    prog('stderr tail: ' + r.stderr[-3000:]); sys.exit(1)
for cell in (['heur', 'e4m3', 'TN', '512', '512', '512', '32'],
             ['firstpick', 'e4m3', 'TN', '512', '512', '512'],
             ['wsmin', 'e4m3', 'TN', '512', '512', '512'],
             ['wscanary', 'e4m3', 'TN', '512', '512', '512']):
    r = subprocess.run([f'{DIR}/statebench'] + cell, capture_output=True, text=True, timeout=300)
    prog(f"smoke {' '.join(cell)}: rc={r.returncode} out={r.stdout.strip()[:500]!r} err={r.stderr[-200:]!r}")
prog('build+smoke done')
