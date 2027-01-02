import json, os, re, subprocess, time

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/exposure")
os.makedirs(WORK, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201", "rocm": "7.2.4",
                    "toolchain": "ROCm 7.2.4 clang/hipcc, --offload-arch=gfx1201",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def sh(cmd, timeout=300, cwd=WORK):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout, cwd=cwd)
    return r.returncode, (r.stdout + r.stderr)

# ---------------- Tier 1: __has_builtin enumeration (device pass only) ------
CANDS = [
    # dense WMMA matrix family
    "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12",
    "__builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12",
    "__builtin_amdgcn_wmma_f16_16x16x16_bf16_w32_gfx12",
    "__builtin_amdgcn_wmma_bf16_16x16x16_bf16_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x32_f16_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x32_bf16_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x32_fp8_fp8_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x32_fp8_bf8_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x32_bf8_fp8_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x32_bf8_bf8_w32_gfx12",
    "__builtin_amdgcn_wmma_i32_16x16x32_iu8_w32_gfx12",
    "__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12",
    "__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12",
    "__builtin_amdgcn_wmma_i32_16x16x64_iu4_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x16_tf32_w32_gfx12",
    # sparse WMMA (WHY S2 confirmed these 11; re-probe as control)
    "__builtin_amdgcn_swmmac_f32_16x16x32_f16_w32",
    "__builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32",
    "__builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32",
    # packed dot family
    "__builtin_amdgcn_sdot4", "__builtin_amdgcn_udot4",
    "__builtin_amdgcn_sdot8", "__builtin_amdgcn_udot8",
    "__builtin_amdgcn_sdot2", "__builtin_amdgcn_udot2",
    "__builtin_amdgcn_fdot2",
    "__builtin_amdgcn_sudot4", "__builtin_amdgcn_sudot8",
    # CDNA MFMA family (expected: absent on RDNA)
    "__builtin_amdgcn_mfma_f32_16x16x16f16",
    "__builtin_amdgcn_mfma_f32_32x32x8f16",
    "__builtin_amdgcn_mfma_i32_16x16x32i8",
    # FP8/BF8 conversion family
    "__builtin_amdgcn_cvt_pk_fp8_f32", "__builtin_amdgcn_cvt_pk_bf8_f32",
    "__builtin_amdgcn_cvt_sr_fp8_f32", "__builtin_amdgcn_cvt_sr_bf8_f32",
    "__builtin_amdgcn_cvt_f32_fp8", "__builtin_amdgcn_cvt_f32_bf8",
    "__builtin_amdgcn_cvt_pk_fp8_f16", "__builtin_amdgcn_cvt_pk_bf8_f16",
    "__builtin_amdgcn_cvt_scale_pk8_fp8_f32",
    "__builtin_amdgcn_cvt_scale_sr_fp8_f32",
]
src = []
for i, name in enumerate(CANDS):
    src.append(f"#if __has_builtin({name})\nTOKEN_YES_{i}\n#else\nTOKEN_NO_{i}\n#endif")
probe = "\n".join(src) + "\n"
with open(os.path.join(WORK, "hasbuiltin.cpp"), "w") as f:
    f.write(probe)
rc, out = sh("/opt/rocm/bin/hipcc -x hip --offload-arch=gfx1201 --cuda-device-only -E hasbuiltin.cpp -o hasbuiltin.ii")
hasb = {}
for i, name in enumerate(CANDS):
    hasb[name] = f"TOKEN_YES_{i}" in out
res["has_builtin_device_pass"] = hasb
beat(f"tier1 enumeration done: {sum(hasb.values())}/{len(CANDS)} present")

# ---------------- Tier 2: call probes + disassembly --------------------------
HDR = "#include <hip/hip_runtime.h>\n#include <cstdint>\n"
CALLS = {
    "wmma_fp8_fp8": HDR + r'''
typedef float v8f32 __attribute__((ext_vector_type(8)));
typedef int v4i32 __attribute__((ext_vector_type(4)));
__global__ void k(const int* a, const int* b, float* c) {
  v4i32 A = {a[0],a[1],a[2],a[3]}; v4i32 B = {b[0],b[1],b[2],b[3]};
  v8f32 C = {0,0,0,0,0,0,0,0};
  C = __builtin_amdgcn_wmma_f32_16x16x32_fp8_fp8_w32_gfx12(A, B, C);
  reinterpret_cast<v8f32*>(c)[0] = C;
}''',
    "wmma_fp8_bf8": HDR + r'''
typedef float v8f32 __attribute__((ext_vector_type(8)));
typedef int v4i32 __attribute__((ext_vector_type(4)));
__global__ void k(const int* a, const int* b, float* c) {
  v4i32 A = {a[0],a[1],a[2],a[3]}; v4i32 B = {b[0],b[1],b[2],b[3]};
  v8f32 C = {0,0,0,0,0,0,0,0};
  C = __builtin_amdgcn_wmma_f32_16x16x32_fp8_bf8_w32_gfx12(A, B, C);
  reinterpret_cast<v8f32*>(c)[0] = C;
}''',
    "wmma_f16": HDR + r'''
typedef _Float16 v8f16 __attribute__((ext_vector_type(8)));
typedef float v8f32 __attribute__((ext_vector_type(8)));
__global__ void k(const _Float16* a, const _Float16* b, float* c) {
  v8f16 A, B; for (int i=0;i<8;i++){A[i]=a[i];B[i]=b[i];}
  v8f32 C = {0,0,0,0,0,0,0,0};
  C = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B, C);
  reinterpret_cast<v8f32*>(c)[0] = C;
}''',
    "wmma_bf16": HDR + r'''
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef float v8f32 __attribute__((ext_vector_type(8)));
__global__ void k(const __bf16* a, const __bf16* b, float* c) {
  v8bf16 A, B; for (int i=0;i<8;i++){A[i]=a[i];B[i]=b[i];}
  v8f32 C = {0,0,0,0,0,0,0,0};
  C = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A, B, C);
  reinterpret_cast<v8f32*>(c)[0] = C;
}''',
    "sdot4": HDR + r'''
__global__ void k(const int* a, const int* b, int* c) {
  c[0] = __builtin_amdgcn_sdot4(a[0], b[0], c[0], false);
}''',
    "udot4": HDR + r'''
__global__ void k(const int* a, const int* b, int* c) {
  c[0] = __builtin_amdgcn_udot4(a[0], b[0], c[0], false);
}''',
    "sdot8": HDR + r'''
__global__ void k(const long* a, const long* b, int* c) {
  c[0] = __builtin_amdgcn_sdot8((int)a[0], (int)b[0], c[0], false);
}''',
    "fdot2": HDR + r'''
typedef _Float16 v2f16 __attribute__((ext_vector_type(2)));
__global__ void k(const _Float16* a, const _Float16* b, float* c) {
  v2f16 A = {a[0], a[1]}; v2f16 B = {b[0], b[1]};
  c[0] = __builtin_amdgcn_fdot2(A, B, c[0], false, false);
}''',
    "cvt_pk_fp8": HDR + r'''
__global__ void k(const float* a, int* c) {
  c[0] = __builtin_amdgcn_cvt_pk_fp8_f32(a[0], a[1], c[0], false);
}''',
    "cvt_pk_bf8": HDR + r'''
__global__ void k(const float* a, int* c) {
  c[0] = __builtin_amdgcn_cvt_pk_bf8_f32(a[0], a[1], c[0], false);
}''',
    "cvt_sr_fp8": HDR + r'''
__global__ void k(const float* a, int* c) {
  c[0] = __builtin_amdgcn_cvt_sr_fp8_f32(a[0], c[0], 0, 0);
}''',
}
callres = {}
for name, code in CALLS.items():
    fn = f"call_{name}.cpp"
    with open(os.path.join(WORK, fn), "w") as f:
        f.write(code)
    rc, out = sh(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -c {fn} -o call_{name}.o")
    entry = {"call_compiles": rc == 0}
    if rc != 0:
        entry["error"] = out.strip().split("\n")[0][:240] if out.strip() else "?"
    else:
        rc2, dis = sh(f"/opt/rocm/bin/llvm-objdump -d call_{name}.o | grep -oE 'v_[a-z0-9_]+' | sort -u")
        entry["instructions"] = sorted(set(re.findall(r"v_[a-z0-9_]+", dis)))
    callres[name] = entry
    beat(f"call probe {name}: compiles={entry['call_compiles']}")
res["call_probes"] = callres

with open(os.path.join(OUT, "s1_exposure.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({"present": [k for k, v in hasb.items() if v],
                  "absent": [k for k, v in hasb.items() if not v],
                  "calls": {k: v.get("call_compiles") for k, v in callres.items()},
                  "instr": {k: v.get("instructions") for k, v in callres.items() if v.get("call_compiles")}},
                 indent=1), flush=True)
beat("exposure census complete")
