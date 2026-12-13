#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
#define CK(x) do{ hipError_t e=(x); if(e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(e), __LINE__); fflush(stdout); exit(2);} }while(0)
#define BK(x) do{ hipblasStatus_t s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLAS ERR %d @%d\n", (int)s, __LINE__); fflush(stdout); exit(3);} }while(0)
int main(int argc, char** argv){
  int algoIdx = argc > 1 ? atoi(argv[1]) : 0;
  CK(hipSetDevice(1));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 1));
  printf("DEVICE: %s arch=%s\n", prop.name, prop.gcnArchName); fflush(stdout);
  hipblasLtHandle_t h; BK(hipblasLtCreate(&h));
  const int M=64, N=64, K=64;
  vector<__half> Abuf((size_t)K*M), Bbuf((size_t)K*N);
  for(int i=0;i<M;i++) for(int k=0;k<K;k++) Abuf[(size_t)k + (size_t)i*K] = __float2half(i==k?1.0f:0.0f);
  for(int k=0;k<K;k++) for(int j=0;j<N;j++) Bbuf[(size_t)k + (size_t)j*K] = __float2half(k<32 ? (float)(k*64+j+1) : 0.0f);
  vector<float> biasf(N, 0.0f);
  const size_t BIGF = 8388608;            // 32 MiB of floats
  const size_t DOFF = 2097152;            // D placed at +8 MiB (float units)
  vector<float> big(BIGF, 0.0f);
  void *dA,*dB,*dC,*dBig,*dBias;
  CK(hipMalloc(&dBig, BIGF*4));
  CK(hipMalloc(&dA, Abuf.size()*2)); CK(hipMalloc(&dB, Bbuf.size()*2));
  CK(hipMalloc(&dC, (size_t)M*N*4));
  CK(hipMalloc(&dBias, biasf.size()*4));
  float* dD = (float*)dBig + DOFF;
  CK(hipMemcpy(dA, Abuf.data(), Abuf.size()*2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, Bbuf.data(), Bbuf.size()*2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dC, big.data(), (size_t)M*N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dBig, big.data(), BIGF*4, hipMemcpyHostToDevice));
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
  printf("algos=%d use=%d\n", returned, algoIdx); fflush(stdout);
  void* dWs; CK(hipMalloc(&dWs, 1ull<<20));
  float alpha = 1.0f, beta = 0.0f;
  hipblasStatus_t st = hipblasLtMatmul(h, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dD, lD, &results[algoIdx].algo, dWs, results[algoIdx].workspaceSize, 0);
  printf("matmul st=%d\n", (int)st); fflush(stdout);
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(big.data(), dBig, BIGF*4, hipMemcpyDeviceToHost));
  long nz = 0; long firstNz = -1, lastNz = -1;
  for(size_t o=0;o<BIGF;o++) if(big[o] != 0.0f){ nz++; if(firstNz<0) firstNz=(long)o; lastNz=(long)o; }
  printf("nonzero total=%ld firstRelD=%ld lastRelD=%ld\n", nz, firstNz-(long)DOFF, lastNz-(long)DOFF); fflush(stdout);
  for(size_t o=0;o<BIGF;o++) if(big[o] != 0.0f){
    long v = (long)big[o] - 1;
    printf("NZ rel=%ld val=%g src=(%ld,%ld)\n", (long)o-(long)DOFF, big[o], v/64, v%64); fflush(stdout);
  }
  // C buffer check: did anything write into dC?
  vector<float> cbuf((size_t)M*N, 0.0f);
  CK(hipMemcpy(cbuf.data(), dC, (size_t)M*N*4, hipMemcpyDeviceToHost));
  long cnz = 0; for(size_t o=0;o<(size_t)M*N;o++) if(cbuf[o] != 0.0f) cnz++;
  printf("C buffer nonzero=%ld\n", cnz); fflush(stdout);
  printf("CENSUS3 END\n"); fflush(stdout);
  return 0;
}
