import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job54.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== kernel names in proof .co / hsaco (loose) ===")
emit(run("for F in ~/stage9-proof/lib-proof5/library/gfx1010/*.co ~/stage9-proof/lib-proof5/library/gfx1010/*.hsaco; do echo $F; strings \"$F\" | grep -oE 'Cijk_[A-Za-z0-9_]*MT[0-9]+x[0-9]+x[0-9]+' | sort -u | head -6; done"))
PROBE = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
#define CK(x) do{ hipError_t e=(x); if(e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(e), __LINE__); fflush(stdout); exit(2);} }while(0)
#define BK(x) do{ hipblasStatus_t s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLAS ERR %d @%d\n", (int)s, __LINE__); fflush(stdout); exit(3);} }while(0)
static unsigned long long lcgState;
static int rnd7(){ lcgState = lcgState*6364136223846793005ULL + 1442695040888963407ULL; return (int)((lcgState>>33)%7) - 3; }
static int runCase(hipblasLtHandle_t h, int M, int N, int K, const vector<double>& Al, const vector<double>& Bl, const vector<double>& ref, const vector<double>& bias, const char* name){
  vector<__half> Abuf((size_t)K*M), Bbuf((size_t)K*N);
  for(int i=0;i<M;i++) for(int k=0;k<K;k++) Abuf[(size_t)k + (size_t)i*K] = __float2half((float)Al[(size_t)i*K+k]);
  for(int k=0;k<K;k++) for(int j=0;j<N;j++) Bbuf[(size_t)k + (size_t)j*K] = __float2half((float)Bl[(size_t)k*N+j]);
  vector<float> biasf(N), Cbuf((size_t)M*N, 0.0f);
  for(int j=0;j<N;j++) biasf[j]=(float)bias[j];
  void *dA,*dB,*dC,*dD,*dBias;
  CK(hipMalloc(&dA, Abuf.size()*2)); CK(hipMalloc(&dB, Bbuf.size()*2));
  CK(hipMalloc(&dC, Cbuf.size()*4)); CK(hipMalloc(&dD, Cbuf.size()*4));
  CK(hipMalloc(&dBias, biasf.size()*4));
  CK(hipMemcpy(dA, Abuf.data(), Abuf.size()*2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, Bbuf.data(), Bbuf.size()*2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dC, Cbuf.data(), Cbuf.size()*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dBias, biasf.data(), biasf.size()*4, hipMemcpyHostToDevice));
  hipblasLtMatmulDesc_t desc; BK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  hipblasOperation_t tA = HIPBLAS_OP_T, tB = HIPBLAS_OP_N;
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)));
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB)));
  hipblasLtEpilogue_t epi = HIPBLASLT_EPILOGUE_BIAS;
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &dBias, sizeof(dBias)));
  hipDataType biasType = HIP_R_32F;
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)));
  hipblasLtMatrixLayout_t lA,lB,lC,lD;
  BK(hipblasLtMatrixLayoutCreate(&lA, HIP_R_16F, K, M, K));
  BK(hipblasLtMatrixLayoutCreate(&lB, HIP_R_16F, K, N, K));
  BK(hipblasLtMatrixLayoutCreate(&lC, HIP_R_32F, M, N, M));
  BK(hipblasLtMatrixLayoutCreate(&lD, HIP_R_32F, M, N, M));
  hipblasLtMatmulPreference_t pref; BK(hipblasLtMatmulPreferenceCreate(&pref));
  size_t maxWsPref = 64ull<<20;
  BK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxWsPref, sizeof(maxWsPref)));
  hipblasLtMatmulHeuristicResult_t results[4]; int returned = 0;
  BK(hipblasLtMatmulAlgoGetHeuristic(h, desc, lA, lB, lC, lD, pref, 4, results, &returned));
  printf("CASE %s M=%d N=%d K=%d algos=%d\n", name, M, N, K, returned); fflush(stdout);
  int caseFail = 0;
  if(returned==0) caseFail = 1;
  size_t wsNeed = 1ull<<20;
  for(int a=0;a<returned;a++) if(results[a].workspaceSize > wsNeed) wsNeed = results[a].workspaceSize;
  void* dWs; CK(hipMalloc(&dWs, wsNeed));
  float alpha = 1.0f, beta = 0.0f;
  vector<float> Dout((size_t)M*N);
  for(int a=0;a<returned;a++){
    CK(hipMemset(dD, 0, Cbuf.size()*4));
    hipblasStatus_t st = hipblasLtMatmul(h, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dD, lD, &results[a].algo, dWs, results[a].workspaceSize, 0);
    if(st != HIPBLAS_STATUS_SUCCESS){ printf("  algo %d MATMUL ERR %d\n", a, (int)st); fflush(stdout); caseFail++; continue; }
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(Dout.data(), dD, Cbuf.size()*4, hipMemcpyDeviceToHost));
    long mism = 0;
    for(int j=0;j<N;j++) for(int i=0;i<M;i++){
      double got = Dout[(size_t)i + (size_t)j*M]; double want = ref[(size_t)i*N+j];
      if(got != want){ if(mism < 5) printf("  MISMATCH algo%d (i=%d,j=%d) got=%g want=%g\n", a, i, j, got, want); mism++; }
    }
    printf("  algo %d mismatches=%ld / %zu\n", a, mism, (size_t)M*N); fflush(stdout);
    if(mism) caseFail++;
  }
  hipFree(dA); hipFree(dB); hipFree(dC); hipFree(dD); hipFree(dBias); hipFree(dWs);
  hipblasLtMatrixLayoutDestroy(lA); hipblasLtMatrixLayoutDestroy(lB); hipblasLtMatrixLayoutDestroy(lC); hipblasLtMatrixLayoutDestroy(lD);
  hipblasLtMatmulDescDestroy(desc); hipblasLtMatmulPreferenceDestroy(pref);
  return caseFail;
}
int main(){
  CK(hipSetDevice(1));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 1));
  printf("DEVICE: %s arch=%s\n", prop.name, prop.gcnArchName); fflush(stdout);
  hipblasLtHandle_t h; BK(hipblasLtCreate(&h));
  int fails = 0;
  for(int half=0; half<2; half++){
    int S=64; vector<double> Al((size_t)S*S,0.0), Bl((size_t)S*S,0.0), bias(S,0.0);
    for(int i=0;i<S;i++) Al[(size_t)i*S+i]=1.0;
    for(int k=0;k<S;k++) for(int j=0;j<S;j++){ double v=0; if(half==0 && k<32) v=k*64+j+1; if(half==1 && k>=32) v=(k-32)*64+j+1; Bl[(size_t)k*S+j]=v; }
    fails += runCase(h,S,S,S,Al,Bl,Bl,bias, half==0?"ID_A_lo":"ID_A_hi");
  }
  for(int half=0; half<2; half++){
    int S=64; vector<double> Al((size_t)S*S,0.0), Bl((size_t)S*S,0.0), bias(S,0.0);
    for(int k=0;k<S;k++) Bl[(size_t)k*S+k]=1.0;
    for(int i=0;i<S;i++) for(int k=0;k<S;k++){ double v=0; if(half==0 && i<32) v=i*64+k+1; if(half==1 && i>=32) v=(i-32)*64+k+1; Al[(size_t)i*S+k]=v; }
    fails += runCase(h,S,S,S,Al,Bl,Al,bias, half==0?"ID_B_lo":"ID_B_hi");
  }
  int rands[3] = {64, 512, 1024};
  for(int ri=0; ri<3; ri++){
    int S=rands[ri]; lcgState = 999 + S;
    vector<double> Al((size_t)S*S), Bl((size_t)S*S), ref((size_t)S*S), bias(S);
    for(auto& v : Al) v = rnd7();
    for(auto& v : Bl) v = rnd7();
    for(int j=0;j<S;j++) bias[j] = 500 + (j%64);
    for(int i=0;i<S;i++) for(int j=0;j<S;j++){ double s = bias[j]; for(int k=0;k<S;k++) s += Al[(size_t)i*S+k]*Bl[(size_t)k*S+j]; ref[(size_t)i*S+j]=s; }
    fails += runCase(h,S,S,S,Al,Bl,ref,bias,"RAND_BIAS");
  }
  int mods[2] = {512, 1024};
  for(int mi=0; mi<2; mi++){
    int S=mods[mi]; vector<double> Al((size_t)S*S,0.0), Bl((size_t)S*S,0.0), bias(S,0.0);
    for(int i=0;i<S;i++) Al[(size_t)i*S+i]=1.0;
    for(int k=0;k<S;k++) for(int j=0;j<S;j++) Bl[(size_t)k*S+j] = (double)((k*64 + j) % 2048) - 1024.0;
    fails += runCase(h,S,S,S,Al,Bl,Bl,bias,"ID_A_MOD");
  }
  for(int mi=0; mi<2; mi++){
    int S=mods[mi]; vector<double> Al((size_t)S*S,0.0), Bl((size_t)S*S,0.0), bias(S,0.0);
    for(int k=0;k<S;k++) Bl[(size_t)k*S+k]=1.0;
    for(int i=0;i<S;i++) for(int k=0;k<S;k++) Al[(size_t)i*S+k] = (double)((i*64 + k) % 2048) - 1024.0;
    fails += runCase(h,S,S,S,Al,Bl,Al,bias,"ID_B_MOD");
  }
  printf("PROBE_FAILS=%d\n", fails); fflush(stdout);
  hipblasLtDestroy(h);
  return fails ? 1 : 0;
}
'''
open(os.path.expanduser('~/stage9-proof/probe_fp16.cpp'),'w').write(PROBE)
emit("=== compile probe ===")
emit(run("INST=$HOME/stage9-proof/install-proof; /opt/rocm-7.2.4/bin/hipcc -O2 -I$INST/include ~/stage9-proof/probe_fp16.cpp -o ~/stage9-proof/probe_fp16 -L$INST/lib -lhipblaslt -Wl,-rpath,$INST/lib 2>&1 | head -8; ls -la ~/stage9-proof/probe_fp16 2>/dev/null"))
emit("=== run probe on 5700 XT ===")
emit(run("cd ~/stage9-proof && timeout 1500 ./probe_fp16 2>&1; echo PROBE_EXIT=$?", timeout=1700))
print("DONE_STAGE9_JOB54", flush=True)
