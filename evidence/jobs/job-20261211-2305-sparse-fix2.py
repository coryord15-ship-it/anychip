import subprocess, time, os

def sh(cmd, timeout=300):
    print(f"$ {cmd[:110]}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")

print("SPARSE-FIX2 START", flush=True)
for pat in ["llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cl[i]"]:
    sh(f"pkill -f '{pat}' ; true", timeout=30)
time.sleep(3)

CPP = r'''
#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>
#include <cstdio>
static const char* sname(rocsparse_status s){
  switch(s){case rocsparse_status_success:return "success";case rocsparse_status_invalid_handle:return "invalid_handle";
  case rocsparse_status_not_implemented:return "not_implemented";case rocsparse_status_invalid_pointer:return "invalid_pointer";
  case rocsparse_status_invalid_size:return "invalid_size";case rocsparse_status_memory_error:return "memory_error";
  case rocsparse_status_internal_error:return "internal_error";case rocsparse_status_invalid_value:return "invalid_value";
  case rocsparse_status_arch_mismatch:return "arch_mismatch";default:return "other";}
}
#define CK(tag, expr) do{ rocsparse_status _s=(expr); printf("%s -> %s(%d)\n", tag, sname(_s), (int)_s); }while(0)
int run_variant(const char* name, int pass_size_ptr, int dummy_buf, int use_pre){
  int rp[5]={0,2,3,5,6}; int ci[6]={0,2,1,2,3,0}; float vv[6]={1,2,3,4,5,6};
  float hx[4]={1,1,1,1}; float hy[4]={0,0,0,0}; float want[4]={3,3,9,6};
  int *d_rp,*d_ci; float *d_v,*d_x,*d_y;
  hipMalloc(&d_rp,5*sizeof(int)); hipMalloc(&d_ci,6*sizeof(int)); hipMalloc(&d_v,6*sizeof(float));
  hipMalloc(&d_x,4*sizeof(float)); hipMalloc(&d_y,4*sizeof(float));
  hipMemcpy(d_rp,rp,5*sizeof(int),hipMemcpyHostToDevice); hipMemcpy(d_ci,ci,6*sizeof(int),hipMemcpyHostToDevice);
  hipMemcpy(d_v,vv,6*sizeof(float),hipMemcpyHostToDevice); hipMemcpy(d_x,hx,4*sizeof(float),hipMemcpyHostToDevice);
  hipMemcpy(d_y,hy,4*sizeof(float),hipMemcpyHostToDevice);
  rocsparse_handle h; CK("create_handle", rocsparse_create_handle(&h));
  CK("set_pointer_mode_host", rocsparse_set_pointer_mode(h, rocsparse_pointer_mode_host));
  rocsparse_spmat_descr mat; rocsparse_dnvec_descr vx, vy;
  CK("create_csr", rocsparse_create_csr_descr(&mat,4,4,6,d_rp,d_ci,d_v,rocsparse_indextype_i32,rocsparse_indextype_i32,rocsparse_index_base_zero,rocsparse_datatype_f32_r));
  CK("create_dnvec_x", rocsparse_create_dnvec_descr(&vx,4,d_x,rocsparse_datatype_f32_r));
  CK("create_dnvec_y", rocsparse_create_dnvec_descr(&vy,4,d_y,rocsparse_datatype_f32_r));
  float alpha=1.0f, beta=0.0f; size_t bufsz=0; void* dbuf=nullptr;
  CK("stage_buffer_size", rocsparse_spmv(h, rocsparse_operation_none, &alpha, mat, vx, &beta, vy, rocsparse_datatype_f32_r, rocsparse_spmv_alg_default, rocsparse_spmv_stage_buffer_size, &bufsz, nullptr));
  size_t alloc = bufsz; if(dummy_buf && alloc<4096) alloc=4096;
  if(alloc>0) hipMalloc(&dbuf, alloc);
  printf("%s bufsz=%zu alloc=%zu dbuf=%p pass_size_ptr=%d pre=%d\n", name, bufsz, alloc, dbuf, pass_size_ptr, use_pre);
  size_t* szp = pass_size_ptr ? &bufsz : nullptr;
  if(use_pre) CK("stage_preprocess", rocsparse_spmv(h, rocsparse_operation_none, &alpha, mat, vx, &beta, vy, rocsparse_datatype_f32_r, rocsparse_spmv_alg_default, rocsparse_spmv_stage_preprocess, szp, dbuf));
  CK("stage_compute", rocsparse_spmv(h, rocsparse_operation_none, &alpha, mat, vx, &beta, vy, rocsparse_datatype_f32_r, rocsparse_spmv_alg_default, rocsparse_spmv_stage_compute, szp, dbuf));
  hipMemcpy(hy, d_y, 4*sizeof(float), hipMemcpyDeviceToHost);
  float maxerr=0; for(int i=0;i<4;i++){ float d=hy[i]-want[i]; if(d<0)d=-d; if(d>maxerr)maxerr=d; }
  printf("%s RESULT maxerr=%.6f y=[%.1f %.1f %.1f %.1f]\n", name, maxerr, hy[0],hy[1],hy[2],hy[3]);
  return 0;
}
int main(){
  hipSetDevice(0);
  printf("== E: size-ptr + dummy buf + preprocess ==\n"); run_variant("E", 1, 1, 1);
  printf("== F: size-ptr + dummy buf, no preprocess ==\n"); run_variant("F", 1, 1, 0);
  printf("== G: nullptr size + dummy buf + preprocess ==\n"); run_variant("G", 0, 1, 1);
  printf("DONE\n");
  return 0;
}
'''
with open("/home/user/sparse-fix/sparse_test2.cpp", "w") as f: f.write(CPP)
rc, out = sh("cd /home/user/sparse-fix && ROCM_PATH=/opt/rocm-7.2.4 /opt/rocm-7.2.4/bin/hipcc -O2 -o sparse_test2 sparse_test2.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lrocsparse -lamdhip64 2>&1 | grep -E 'error|Error' | head -5; echo BUILD_DONE", timeout=600)
print("compile:", out.strip()[:200], flush=True)
rc, out = sh("cd /home/user/sparse-fix && HIP_VISIBLE_DEVICES=0 ./sparse_test2", timeout=300)
print("RUN OUTPUT:\n", out, flush=True)
with open("/home/user/sparse-fix/result2.txt", "w") as f: f.write(out)

LLAMA = "/home/user/src/llama.cpp"
MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' "
       f"-ngl 99 --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080 > /home/user/sparse-fix/qtip-restore2.log 2>&1 < /dev/null & echo started")
sh(cmd, timeout=60)
healthy = False
for i in range(24):
    time.sleep(5)
    rc, out = sh("curl -s --max-time 5 http://127.0.0.1:8080/health", timeout=30)
    if "ok" in out.lower(): healthy = True; break
print("QTIP_HEALTHY" if healthy else "QTIP_NOT_HEALTHY_YET", flush=True)
print("SPARSE-FIX2 END", flush=True)
