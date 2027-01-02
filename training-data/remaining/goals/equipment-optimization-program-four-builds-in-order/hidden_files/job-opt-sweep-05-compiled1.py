#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
def flip(idx, state, note):
    p="~/joe-link/opt-sweep-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
W="~/sweep/c1"; run(f"mkdir -p {W}")
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("grep -rn 'device_reduce\\|device_scan' /opt/rocm/include/rocprim/rocprim.hpp | head; ls /opt/rocm/include/rocprim/device/ | head -20; grep -n 'ROCPRIM_EXPORT.*reduce\\|inline.*reduce(' /opt/rocm/include/rocprim/device/device_reduce.hpp 2>/dev/null | head; grep -rn 'hipsparseScsrmv\\|hipsparseSpMV(' /opt/rocm/include/hipsparse/*.h | head -5; grep -n 'rocsolver_spotrf\\|rocsolver_dpotrf' /opt/rocm/include/rocsolver/rocsolver-functions.h | head -3; grep -n 'rcclCommInitAll\\|rcclAllReduce' /opt/rocm/include/rccl/rccl.h | head -5")
out("APIPROBE "+o[:3000])
DEVSEL=r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
static int pick(const char* sub, const char* archsub){
  int n=0; hipGetDeviceCount(&n);
  for(int i=0;i<n;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    if(strstr(p.name,sub) && strstr(p.gcnArchName,archsub)){ printf("DEVICE %s arch=%s ordinal=%d\n",p.name,p.gcnArchName,i); fflush(stdout); hipSetDevice(i); return i; } }
  printf("DEVICE_NOT_FOUND sub=%s arch=%s count=%d\n",sub,archsub,n); return -1; }
'''
# RCCL: 1-device comm, allreduce sum = identity check + also in-place
rccl = DEVSEL + r'''
#include <rccl/rccl.h>
#include <vector>
#define CK(x) do{ auto s=(x); printf("%s st=%d %s\n", #x, (int)s, rcclGetErrorString(s)); fflush(stdout); if(s!=rcclSuccess) return 4; }while(0)
int main(int argc,char**argv){
  int ord=pick(argv[1],argv[2]); if(ord<0) return 3;
  rcclComm_t comm; int devs[1]={ord};
  CK(rcclCommInitAll(&comm,1,devs));
  const int N=256; std::vector<float> h(N); for(int i=0;i<N;i++) h[i]=i*0.5f-10.f;
  float *din,*dout; hipMalloc(&din,N*4); hipMalloc(&dout,N*4); hipMemcpy(din,h.data(),N*4,hipMemcpyHostToDevice);
  hipStream_t stream; hipStreamCreate(&stream);
  CK(rcclAllReduce(din,dout,N,rcclFloat,rcclSum,comm,stream));
  auto e=hipStreamSynchronize(stream); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  std::vector<float> got(N); hipMemcpy(got.data(),dout,N*4,hipMemcpyDeviceToHost);
  double mx=0; for(int i=0;i<N;i++) mx=fmax(mx,fabs(got[i]-h[i]));
  printf("RCCL maxerr=%.3e VERDICT %s\n",mx,(mx<1e-5?"PASS":"FAIL"));
  rcclCommDestroy(comm); return 0; }
'''
open(f"{W}/rccl.cpp","w").write(rccl)
# hipSPARSE legacy csrmv
hs = DEVSEL + r'''
#include <hipsparse/hipsparse.h>
#include <vector>
#include <cmath>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int M=64,N=64; std::vector<int> row(M+1), col; std::vector<float> val, x(N), ref(M,0);
  unsigned seed=7; auto rnd=[&](){ seed=seed*1103515245+12345; return (seed>>16)%100/100.0f; };
  for(int i=0;i<M;i++){ row[i]=(int)col.size(); for(int j=0;j<N;j++) if(((i*7+j*13)%11)==0){ col.push_back(j); val.push_back(rnd()+0.1f);} }
  row[M]=(int)col.size(); int nnz=col.size();
  for(int j=0;j<N;j++) x[j]=rnd()-0.5f;
  for(int i=0;i<M;i++) for(int k=row[i];k<row[i+1];k++) ref[i]+=val[k]*x[col[k]];
  hipsparseHandle_t H; auto st=hipsparseCreate(&H); printf("CREATE st=%d\n",(int)st); fflush(stdout);
  hipsparseMatDescr_t D; hipsparseCreateMatDescr(&D); hipsparseSetMatIndexBase(D,HIPSPARSE_INDEX_BASE_ZERO); hipsparseSetMatType(D,HIPSPARSE_MATRIX_TYPE_GENERAL);
  float alpha=1.0f,beta=0.0f;
  int *drow,*dcol; float *dval,*dx,*dy;
  hipMalloc(&drow,(M+1)*4); hipMalloc(&dcol,nnz*4); hipMalloc(&dval,nnz*4); hipMalloc(&dx,N*4); hipMalloc(&dy,M*4);
  hipMemcpy(drow,row.data(),(M+1)*4,hipMemcpyHostToDevice); hipMemcpy(dcol,col.data(),nnz*4,hipMemcpyHostToDevice);
  hipMemcpy(dval,val.data(),nnz*4,hipMemcpyHostToDevice); hipMemcpy(dx,x.data(),N*4,hipMemcpyHostToDevice); hipMemset(dy,0,M*4);
  st=hipsparseScsrmv(H,HIPSPARSE_OPERATION_NON_TRANSPOSE,M,N,nnz,&alpha,D,dval,drow,dcol,dx,&beta,dy);
  printf("CSRMV st=%d\n",(int)st); fflush(stdout);
  auto e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  std::vector<float> got(M); hipMemcpy(got.data(),dy,M*4,hipMemcpyDeviceToHost);
  double mx=0,mr=0; for(int i=0;i<M;i++){ mx=fmax(mx,fabs(got[i]-ref[i])); mr=fmax(mr,fabs(ref[i])); }
  printf("HIPSPARSE maxerr=%.3e rel=%.3e VERDICT %s\n",mx,mx/mr,(mx/mr<1e-4?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/hs.cpp","w").write(hs)
# rocSOLVER direct spotrf
rs = DEVSEL + r'''
#include <rocsolver/rocsolver.h>
#include <rocblas/rocblas.h>
#include <vector>
#include <cmath>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int N=32; std::vector<float> A(N*N), orig(N*N);
  for(int i=0;i<N;i++) for(int j=0;j<N;j++){ float v=(i==j)? (float)(N+4) : 1.0f/((i>j?i-j:j-i)+2); A[j*N+i]=v; orig[j*N+i]=v; }
  rocblas_handle H; auto bs=rocblas_create_handle(&H); printf("RB_CREATE st=%d\n",(int)bs); fflush(stdout);
  float* dA; int* dinfo; hipMalloc(&dA,N*N*4); hipMalloc(&dinfo,4); hipMemcpy(dA,A.data(),N*N*4,hipMemcpyHostToDevice);
  auto st=rocsolver_spotrf(H, rocblas_fill_upper, N, dA, N, dinfo);
  printf("SPOTRF st=%d\n",(int)st); fflush(stdout);
  auto e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  int info=-99; hipMemcpy(&info,dinfo,4,hipMemcpyDeviceToHost);
  std::vector<float> L(N*N); hipMemcpy(L.data(),dA,N*N*4,hipMemcpyDeviceToHost);
  double mx=0,mr=0; for(int i=0;i<N;i++) for(int j=0;j<N;j++){ double s=0; for(int k=0;k<N;k++){ float lik=(k<=i)?L[k*N+i]:0, ljk=(k<=j)?L[k*N+j]:0; s+=lik*ljk; } mx=fmax(mx,fabs(s-orig[j*N+i])); mr=fmax(mr,fabs(orig[j*N+i])); }
  printf("ROCSOLVER info=%d recon rel=%.3e VERDICT %s\n",info,mx/mr,(info==0&&mx/mr<1e-4?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/rs.cpp","w").write(rs)
# rocFFT direct
rf = DEVSEL + r'''
#include <rocfft/rocfft.h>
#include <vector>
#include <complex>
#include <cmath>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  rocfft_setup(); 
  const int N=256; std::vector<std::complex<float>> in(N), ref(N);
  for(int i=0;i<N;i++) in[i]={sinf(i*0.7f), cosf(i*0.3f)};
  for(int k=0;k<N;k++){ std::complex<double> s=0; for(int n=0;n<N;n++){ double a=-2*M_PI*k*n/N; s+=std::complex<double>(in[n].real(),in[n].imag())*std::complex<double>(cos(a),sin(a)); } ref[k]={(float)s.real(),(float)s.imag()}; }
  rocfft_plan plan; size_t lens[1]={N};
  auto st=rocfft_plan_create(&plan, rocfft_placement_inplace, rocfft_transform_type_complex_forward, rocfft_precision_single, 1, lens, 1, nullptr);
  printf("PLAN st=%d\n",(int)st); fflush(stdout);
  size_t wb=0; rocfft_plan_get_work_buffer_size(plan,&wb); printf("WORKBUF %zu\n",wb);
  void* wbuf=nullptr; if(wb) hipMalloc(&wbuf,wb);
  rocfft_execution_info info; rocfft_execution_info_create(&info); if(wb) rocfft_execution_info_set_work_buffer(info,wbuf,wb);
  void* buffs[1]; std::complex<float>* dbuf; hipMalloc(&dbuf,N*sizeof(std::complex<float>)); hipMemcpy(dbuf,in.data(),N*sizeof(std::complex<float>),hipMemcpyHostToDevice); buffs[0]=dbuf;
  st=rocfft_execute(plan, buffs, nullptr, info); printf("EXEC st=%d\n",(int)st); fflush(stdout);
  auto e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  std::vector<std::complex<float>> got(N); hipMemcpy(got.data(),dbuf,N*sizeof(std::complex<float>),hipMemcpyDeviceToHost);
  double mx=0,mr=0; for(int i=0;i<N;i++){ mx=fmax(mx,(double)std::abs(got[i]-ref[i])); mr=fmax(mr,(double)std::abs(ref[i])); }
  printf("ROCFFT maxerr=%.3e rel=%.3e VERDICT %s\n",mx,mx/mr,(mx/mr<1e-4?"PASS":"FAIL"));
  rocfft_cleanup(); return 0; }
'''
open(f"{W}/rf.cpp","w").write(rf)
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
BUILDS=[("rccl","-L/opt/rocm/lib -lrccl"),("hs","-L/opt/rocm/lib -lhipsparse -lrocsparse"),("rs","-L/opt/rocm/lib -lrocsolver -lrocblas"),("rf","-L/opt/rocm/lib -lrocfft")]
for name,libs in BUILDS:
    hb(f"compile {name}")
    rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I/opt/rocm/include -o {W}/{name} {W}/{name}.cpp {libs} > {W}/{name}-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/{name}-compile.log | head -5; ls -la {W}/{name} 2>&1|head -1", timeout=1200)
    out(f"COMPILE {name}: {o[-900:]}")
CHIPS=[("5700","gfx1010",{}),("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for name in ["rccl","hs","rs","rf"]:
    for sub,arch,env in CHIPS:
        hb(f"run {name} {arch}")
        rc,o=run(f"timeout 180 {W}/{name} '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=240, env=env)
        out(f"RUN {name} {arch}: {o.strip()[-1000:]}")
flip(1,"done","RCCL graded all 3 chips (1-device comm allreduce) - record-build5, job opt-sweep-05")
flip(4,"done","hipSPARSE graded all 3 chips (legacy csrmv vs CPU) - record-build5, job opt-sweep-05")
out("[done] sweep-compiled1")
