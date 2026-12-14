import subprocess, time, os, sys

def sh(cmd, timeout=300):
    print(f"$ {cmd[:120]}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")

print("SPARSE-FIX START", flush=True)
# 1) clean slate: stop Q-tip and any orphans (window approved by Cory 23:00)
for pat in ["llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cl[i]"]:
    sh(f"pkill -f '{pat}' ; true", timeout=30)
time.sleep(3)
rc, out = sh("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\[0\]' | head -4", timeout=60)
print("VRAM after unload:", out.strip()[:200], flush=True)

CPP = r'''
#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>
#include <cstdio>
#include <cstring>
#include <vector>
static const char* sname(rocsparse_status s){
  switch(s){case rocsparse_status_success:return "success";case rocsparse_status_invalid_handle:return "invalid_handle";
  case rocsparse_status_not_implemented:return "not_implemented";case rocsparse_status_invalid_pointer:return "invalid_pointer";
  case rocsparse_status_invalid_size:return "invalid_size";case rocsparse_status_memory_error:return "memory_error";
  case rocsparse_status_internal_error:return "internal_error";case rocsparse_status_invalid_value:return "invalid_value";
  case rocsparse_status_arch_mismatch:return "arch_mismatch";default:return "other";}
}
// 4x4 CSR, nnz=6: [1 0 2 0; 0 3 0 0; 0 0 4 5; 6 0 0 0], x=[1,1,1,1] -> y=[3,3,9,6]
int run_variant(const char* name, rocsparse_spmv_alg alg, int use_pre){
  int rp[5]={0,2,3,5,6}; int ci[6]={0,2,1,2,3,0}; float vv[6]={1,2,3,4,5,6};
  float hx[4]={1,1,1,1}; float hy[4]={0,0,0,0}; float want[4]={3,3,9,6};
  int *d_rp,*d_ci; float *d_v,*d_x,*d_y;
  hipMalloc(&d_rp,5*sizeof(int)); hipMalloc(&d_ci,6*sizeof(int)); hipMalloc(&d_v,6*sizeof(float));
  hipMalloc(&d_x,4*sizeof(float)); hipMalloc(&d_y,4*sizeof(float));
  hipMemcpy(d_rp,rp,5*sizeof(int),hipMemcpyHostToDevice); hipMemcpy(d_ci,ci,6*sizeof(int),hipMemcpyHostToDevice);
  hipMemcpy(d_v,vv,6*sizeof(float),hipMemcpyHostToDevice); hipMemcpy(d_x,hx,4*sizeof(float),hipMemcpyHostToDevice);
  hipMemcpy(d_y,hy,4*sizeof(float),hipMemcpyHostToDevice);
  rocsparse_handle h; rocsparse_create_handle(&h);
  rocsparse_spmat_descr mat; rocsparse_dnvec_descr vx, vy;
  rocsparse_create_csr_descr(&mat,4,4,6,d_rp,d_ci,d_v,rocsparse_indextype_i32,rocsparse_indextype_i32,rocsparse_index_base_zero,rocsparse_datatype_f32_r);
  rocsparse_create_dnvec_descr(&vx,4,d_x,rocsparse_datatype_f32_r);
  rocsparse_create_dnvec_descr(&vy,4,d_y,rocsparse_datatype_f32_r);
  float alpha=1.0f, beta=0.0f; size_t bufsz=0; void* dbuf=nullptr;
  rocsparse_status s1 = rocsparse_spmv(h, rocsparse_operation_none, &alpha, mat, vx, &beta, vy, rocsparse_datatype_f32_r, alg, rocsparse_spmv_stage_buffer_size, &bufsz, nullptr);
  if(s1!=rocsparse_status_success){ printf("%s BUFFER_FAIL %s(%d)\n", name, sname(s1), (int)s1); return 1; }
  if(bufsz>0) hipMalloc(&dbuf, bufsz);
  rocsparse_status sp = rocsparse_status_success;
  if(use_pre) sp = rocsparse_spmv(h, rocsparse_operation_none, &alpha, mat, vx, &beta, vy, rocsparse_datatype_f32_r, alg, rocsparse_spmv_stage_preprocess, nullptr, dbuf);
  if(use_pre && sp!=rocsparse_status_success){ printf("%s PREPROCESS_FAIL %s(%d) bufsz=%zu\n", name, sname(sp), (int)sp, bufsz); return 1; }
  rocsparse_status s2 = rocsparse_spmv(h, rocsparse_operation_none, &alpha, mat, vx, &beta, vy, rocsparse_datatype_f32_r, alg, rocsparse_spmv_stage_compute, nullptr, dbuf);
  if(s2!=rocsparse_status_success){ printf("%s COMPUTE_FAIL %s(%d) bufsz=%zu pre=%d\n", name, sname(s2), (int)s2, bufsz, use_pre); return 1; }
  hipMemcpy(hy, d_y, 4*sizeof(float), hipMemcpyDeviceToHost);
  float maxerr=0; for(int i=0;i<4;i++){ float d=hy[i]-want[i]; if(d<0)d=-d; if(d>maxerr)maxerr=d; }
  printf("%s PASS maxerr=%.6f bufsz=%zu\n", name, maxerr, bufsz);
  return maxerr<1e-5?0:2;
}
int main(){
  int dev=0; hipSetDevice(dev);
  int rc=0;
  rc |= run_variant("A_doctor_exact_default_nopre", rocsparse_spmv_alg_default, 0);
  rc |= run_variant("B_default_with_preprocess", rocsparse_spmv_alg_default, 1);
  rc |= run_variant("C_csr_stream_preprocess", rocsparse_spmv_alg_csr_stream, 1);
  rc |= run_variant("D_csr_adaptive_preprocess", rocsparse_spmv_alg_csr_adaptive, 1);
  printf("DONE rc=%d\n", rc);
  return 0;
}
'''
os.makedirs("/home/user/sparse-fix", exist_ok=True)
with open("/home/user/sparse-fix/sparse_test.cpp", "w") as f: f.write(CPP)
print("source written", flush=True)
rc, out = sh("cd /home/user/sparse-fix && ROCM_PATH=/opt/rocm-7.2.4 /opt/rocm-7.2.4/bin/hipcc -O2 -o sparse_test sparse_test.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lrocsparse -lamdhip64 2>&1 | tail -5", timeout=600)
print("compile rc:", rc, out.strip()[:300], flush=True)
rc, out = sh("cd /home/user/sparse-fix && HIP_VISIBLE_DEVICES=0 ./sparse_test", timeout=300)
print("RUN OUTPUT:\n", out, flush=True)
with open("/home/user/sparse-fix/result.txt", "w") as f: f.write(out)

# 3) restore Q-tip (champion config)
LLAMA = "/home/user/src/llama.cpp"
MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' "
       f"-ngl 99 --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080 > /home/user/sparse-fix/qtip-restore.log 2>&1 < /dev/null & echo started")
rc, out = sh(cmd, timeout=60)
print("qtip relaunch:", out.strip()[:120], flush=True)
healthy = False
for i in range(24):
    time.sleep(5)
    rc, out = sh("curl -s --max-time 5 http://127.0.0.1:8080/health", timeout=30)
    if "ok" in out.lower(): healthy = True; break
print("QTIP_HEALTHY" if healthy else "QTIP_NOT_HEALTHY_YET", flush=True)
print("SPARSE-FIX END", flush=True)
