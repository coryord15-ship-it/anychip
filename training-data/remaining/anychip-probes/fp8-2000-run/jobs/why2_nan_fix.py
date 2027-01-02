import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""W13 fix: rebuild nan_conv WITHOUT piping hipcc through head (the head
truncation killed the first compile), run the hip_fp8.h lane, and run the
raw cvt_pk builtins (fp8 + bf8) with control pairs for byte layout.
Merges results into why2_nan.json."""
import subprocess, time, json, struct
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
W = os.path.expanduser('~/why-phase/nan')
r = subprocess.run(f'cd {W} && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 nan_conv.cpp -o nan_conv > build.log 2>&1; echo RC=$?; tail -3 build.log',
                   shell=True, capture_output=True, text=True)
hb('build: ' + r.stdout.strip().replace('\n', ' | ')[:300])
r = subprocess.run(f'{W}/nan_conv {W}/in.bin', shell=True, capture_output=True, text=True)
hip_rows = {}
for line in r.stdout.strip().splitlines():
    p = line.split()
    if len(p) == 3:
        hip_rows[int(p[0], 16)] = (int(p[1], 16), int(p[2], 16))
hb(f'hip-intrinsic rows: {len(hip_rows)} err={r.stderr.strip()[:150]}')

CPP_PK = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
static uint32_t PAT[18] = {0x7FC00000u,0xFFC00000u,0x7FC00001u,0xFFC00001u,0x7FFFFFFFu,0xFFFFFFFFu,0x7F800001u,0xFF800001u,0x7FBFFFFFu,0xFFBFFFFFu,0x7F800000u,0xFF800000u,0x3F800000u,0xBF800000u,0x43E00000u,0xC3E00000u,0x47600000u,0xC7600000u};
__global__ void kpk(const uint32_t* pat, unsigned int* o8, unsigned int* ob, int n){
    int i = blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    float x; uint32_t b = pat[i]; memcpy(&x, &b, 4);
    o8[i] = __builtin_amdgcn_cvt_pk_fp8_f32(x, 0.0f, 0, false);
    ob[i] = __builtin_amdgcn_cvt_pk_bf8_f32(x, 0.0f, 0, false);
}
__global__ void kctl(unsigned int* o8, unsigned int* ob){
    o8[0] = __builtin_amdgcn_cvt_pk_fp8_f32(1.0f, -1.0f, 0, false);
    o8[1] = __builtin_amdgcn_cvt_pk_fp8_f32(-1.0f, 1.0f, 0, false);
    o8[2] = __builtin_amdgcn_cvt_pk_fp8_f32(2.0f, 4.0f, 0, false);
    ob[0] = __builtin_amdgcn_cvt_pk_bf8_f32(1.0f, -1.0f, 0, false);
    ob[1] = __builtin_amdgcn_cvt_pk_bf8_f32(-1.0f, 1.0f, 0, false);
    ob[2] = __builtin_amdgcn_cvt_pk_bf8_f32(2.0f, 4.0f, 0, false);
}
int main(){
    uint32_t* dp; unsigned int* d8; unsigned int* db; unsigned int* c8; unsigned int* cb;
    hipMalloc(&dp, 18*4); hipMalloc(&d8, 18*4); hipMalloc(&db, 18*4); hipMalloc(&c8, 12); hipMalloc(&cb, 12);
    hipMemcpy(dp, PAT, 18*4, hipMemcpyHostToDevice);
    kpk<<<1, 64>>>(dp, d8, db, 18); kctl<<<1, 1>>>(c8, cb);
    hipError_t e = hipDeviceSynchronize(); if(e){ printf("HIPERR %s\n", hipGetErrorString(e)); return 1; }
    unsigned int h8[18], hb2[18], hc8[3], hcb[3];
    hipMemcpy(h8, d8, 18*4, hipMemcpyDeviceToHost); hipMemcpy(hb2, db, 18*4, hipMemcpyDeviceToHost);
    hipMemcpy(hc8, c8, 12, hipMemcpyDeviceToHost); hipMemcpy(hcb, cb, 12, hipMemcpyDeviceToHost);
    printf("CTL8 %08x %08x %08x\n", hc8[0], hc8[1], hc8[2]);
    printf("CTLB %08x %08x %08x\n", hcb[0], hcb[1], hcb[2]);
    for(int i=0;i<18;i++) printf("PK %08x %08x %08x\n", PAT[i], h8[i], hb2[i]);
    return 0;
}
'''
with open(f'{W}/pk_run.cpp', 'w') as fh: fh.write(CPP_PK)
r = subprocess.run(f'cd {W} && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 pk_run.cpp -o pk_run > pkbuild.log 2>&1; echo RC=$?; tail -3 pkbuild.log',
                   shell=True, capture_output=True, text=True)
hb('pk build: ' + r.stdout.strip().replace('\n', ' | ')[:300])
pk = {'ctl_fp8': [], 'ctl_bf8': [], 'rows': {}}
if os.path.exists(f'{W}/pk_run'):
    r = subprocess.run(f'{W}/pk_run', shell=True, capture_output=True, text=True)
    for line in r.stdout.strip().splitlines():
        p = line.split()
        if len(p) == 4 and p[0] == 'CTL8': pk['ctl_fp8'] = p[1:]
        elif len(p) == 4 and p[0] == 'CTLB': pk['ctl_bf8'] = p[1:]
        elif len(p) == 4 and p[0] == 'PK': pk['rows'][p[1]] = (p[2], p[3])
    hb(f'pk rows: {len(pk["rows"])} ctl8={pk["ctl_fp8"]} ctlb={pk["ctl_bf8"]} err={r.stderr.strip()[:120]}')

d = json.load(open(f'{OUT}/why2_nan.json'))
for row in d['w13']:
    b = int(row['bits'], 16)
    if b in hip_rows:
        row['hip'] = f'{hip_rows[b][0 if row["fmt"]=="e4m3fn" else 1]:02x}'
d['w13_pk_builtin'] = pk
json.dump(d, open(f'{OUT}/why2_nan.json', 'w'), indent=1)
hb('merged into why2_nan.json')
print('DONE')
