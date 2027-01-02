import json, os, subprocess, time

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/exposure")
res = {}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def sh(cmd, timeout=300, cwd=WORK):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout, cwd=cwd)
    return r.returncode, (r.stdout + r.stderr)

# what did objdump actually say last time?
prev = json.load(open(os.path.join(OUT, "s1_exposure_fix.json")))
print("OBJDUMP HEAD f16:", prev["tier2_diag"].get("wmma_f16_objdump_head", "")[:500], flush=True)

# disassembly route B: offload-bundler extraction, then objdump device object
beat("disasm route B")
rc, out = sh("/opt/rocm/bin/clang-offload-bundler --unbundle --type=o "
             "--targets=hip-amdgcn-amd-amdhsa--gfx1201 --input=call_wmma_f16.o "
             "--output=dev_f16.o 2>&1; ls -la dev_f16.o 2>/dev/null; "
             "/opt/rocm/bin/llvm-objdump -d dev_f16.o 2>&1 | grep -oE 'v_[a-z0-9_]+' | sort -u | head")
res["disasm_f16_routeB"] = out.strip()[:800]
print("routeB:", res["disasm_f16_routeB"][:400], flush=True)

# fp8 WMMA: correct spelling is the 16x16x16-named one; iterate fragment types
beat("fp8 wmma signature iteration")
HDR = "#include <hip/hip_runtime.h>\n#include <cstdint>\n"
tmpl = HDR + r'''
typedef float v8f32 __attribute__((ext_vector_type(8)));
typedef int vAT __attribute__((ext_vector_type(AN)));
typedef int vBT __attribute__((ext_vector_type(BN)));
__global__ void k(const int* a, const int* b, float* c) {
  vAT A; vBT B;
  for (int i=0;i<AN;i++) A[i]=a[i];
  for (int i=0;i<BN;i++) B[i]=b[i];
  v8f32 C = {0,0,0,0,0,0,0,0};
  C = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A, B, C);
  reinterpret_cast<v8f32*>(c)[0] = C;
}'''
winner = None
for an, bn in ((4, 4), (2, 2), (8, 8), (4, 2), (2, 4)):
    code = tmpl.replace("AN", str(an)).replace("BN", str(bn))
    with open(os.path.join(WORK, "fp8sig.cpp"), "w") as f:
        f.write(code)
    rc, out = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -c fp8sig.cpp -o fp8sig.o")
    if rc == 0:
        winner = (an, bn)
        res["fp8_wmma_signature"] = f"A=<{an} x i32>, B=<{bn} x i32>, C=<8 x f32>"
        beat(f"fp8 wmma compiles with A=<{an}xi32> B=<{bn}xi32>")
        rc2, dis = sh("/opt/rocm/bin/clang-offload-bundler --unbundle --type=o "
                      "--targets=hip-amdgcn-amd-amdhsa--gfx1201 --input=fp8sig.o "
                      "--output=dev_fp8.o 2>&1; /opt/rocm/bin/llvm-objdump -d dev_fp8.o 2>/dev/null | grep -oE 'v_wmma[a-z0-9_]*' | sort -u")
        res["fp8_wmma_instructions"] = dis.strip().split("\n")
        break
    else:
        res.setdefault("fp8_sig_errors", []).append(out.strip().split("\n")[0][:200])
if not winner:
    beat("fp8 wmma: no fragment-size variant compiled")

# constant-fill correctness for the fp8 winner + f16 control (full executables)
beat("constant-fill runs")
RUN = HDR + r'''
#include <cstdio>
typedef float v8f32 __attribute__((ext_vector_type(8)));
#ifdef FP8ARM
typedef int vAT __attribute__((ext_vector_type(AN)));
typedef int vBT __attribute__((ext_vector_type(BN)));
__global__ void k(const int* a, const int* b, float* c) {
  vAT A; vBT B;
  for (int i=0;i<AN;i++) A[i]=a[i];
  for (int i=0;i<BN;i++) B[i]=b[i];
  v8f32 C = {0,0,0,0,0,0,0,0};
  C = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A, B, C);
  reinterpret_cast<v8f32*>(c)[threadIdx.x*8] = C;
}
#else
typedef _Float16 v8f16 __attribute__((ext_vector_type(8)));
__global__ void k(const _Float16* a, const _Float16* b, float* c) {
  v8f16 A, B; for (int i=0;i<8;i++){A[i]=a[i];B[i]=b[i];}
  v8f32 C = {0,0,0,0,0,0,0,0};
  C = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B, C);
  reinterpret_cast<v8f32*>(c)[threadIdx.x*8] = C;
}
#endif
int main() {
#ifdef FP8ARM
  // e4m3 code for 1.0 is 0x38; pack 4 per i32
  int host_a[AN], host_b[BN];
  for (int i=0;i<AN;i++) host_a[i] = 0x38383838;
  for (int i=0;i<BN;i++) host_b[i] = 0x38383838;
  int *da, *db; float* dc;
  hipMalloc(&da, sizeof(host_a)); hipMalloc(&db, sizeof(host_b));
  hipMalloc(&dc, 32*8*sizeof(float));
  hipMemcpy(da, host_a, sizeof(host_a), hipMemcpyHostToDevice);
  hipMemcpy(db, host_b, sizeof(host_b), hipMemcpyHostToDevice);
  k<<<1,32>>>(da, db, dc);
  float out[32*8]; hipMemcpy(out, dc, sizeof(out), hipMemcpyDeviceToHost);
  float mn=1e30, mx=-1e30; for (float v: out){mn=v<mn?v:mn; mx=v>mx?v:mx;}
  printf("FP8FILL min=%f max=%f expect=32.0\n", mn, mx);
#else
  _Float16 host_a[8], host_b[8];
  for (int i=0;i<8;i++){host_a[i]=(_Float16)1.0f; host_b[i]=(_Float16)1.0f;}
  _Float16 *da, *db; float* dc;
  hipMalloc(&da, sizeof(host_a)); hipMalloc(&db, sizeof(host_b));
  hipMalloc(&dc, 32*8*sizeof(float));
  hipMemcpy(da, host_a, sizeof(host_a), hipMemcpyHostToDevice);
  hipMemcpy(db, host_b, sizeof(host_b), hipMemcpyHostToDevice);
  k<<<1,32>>>(da, db, dc);
  float out[32*8]; hipMemcpy(out, dc, sizeof(out), hipMemcpyDeviceToHost);
  float mn=1e30, mx=-1e30; for (float v: out){mn=v<mn?v:mn; mx=v>mx?v:mx;}
  printf("F16FILL min=%f max=%f expect=16.0\n", mn, mx);
#endif
  return 0;
}'''
if winner:
    code = RUN.replace("AN", str(winner[0])).replace("BN", str(winner[1]))
    with open(os.path.join(WORK, "run_fp8.cpp"), "w") as f:
        f.write(code)
    rc, out = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -DFP8ARM run_fp8.cpp -o run_fp8 && ./run_fp8")
    res["fp8_constfill"] = out.strip()[:300]
    print(res["fp8_constfill"], flush=True)
with open(os.path.join(WORK, "run_f16.cpp"), "w") as f:
    f.write(RUN)
rc, out = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 run_f16.cpp -o run_f16 && ./run_f16")
res["f16_constfill"] = out.strip()[:300]
print(res["f16_constfill"], flush=True)

with open(os.path.join(OUT, "s1_exposure_r3.json"), "w") as f:
    json.dump(res, f, indent=1)
beat("exposure round 3 complete")
