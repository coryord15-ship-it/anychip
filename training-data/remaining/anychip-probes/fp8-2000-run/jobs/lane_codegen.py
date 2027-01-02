#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: LANE codegen study.
#1702 does -O level change FP8 conversion instruction selection?
#1703 fast-math effect on conversion codegen.
#1794 cross-arch (gfx1100/gfx1030 compile-only) conversion codegen.
#1908 conversion instruction-count study (per-element cost of a realistic
       convert chain: f32 -> e4m3 with scale, e4m3 -> f32 expand).
Method: hip_fp8.h conversions compiled at several opt levels; llvm-objdump
disassembly instruction census per kernel; timed runs for the perf leg."""
import subprocess, time, json, re
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
def run(cmd, tmo=900):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo)

SRC = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include <cstdio>
#include <cstdlib>
__global__ void cvt_e4m3(const float* __restrict__ in, unsigned char* __restrict__ out, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) out[i] = __hip_fp8_e4m3(in[i]).__x;
}
__global__ void cvt_e5m2(const float* __restrict__ in, unsigned char* __restrict__ out, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) out[i] = __hip_fp8_e5m2(in[i]).__x;
}
__global__ void expand_e4m3(const unsigned char* __restrict__ in, float* __restrict__ out, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n){ __hip_fp8_e4m3 v; v.__x = in[i]; out[i] = (float)v; }
}
__global__ void cvt_chain(const float* __restrict__ in, unsigned char* __restrict__ out, int n, float scale){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) out[i] = __hip_fp8_e4m3(in[i]*scale).__x;
}
#ifndef NOBENCH
int main(int argc, char** argv){
  int n = 1<<28;
  float* hin = (float*)malloc((size_t)n*4); unsigned char* hout = (unsigned char*)malloc(n);
  for (int i=0;i<n;i++) hin[i] = (float)((i*2654435761u)%200001 - 100000)/100000.0f;
  float *din; unsigned char *dout;
  hipMalloc(&din, (size_t)n*4); hipMalloc(&dout, n);
  hipMemcpy(din, hin, (size_t)n*4, hipMemcpyHostToDevice);
  dim3 grid((n+255)/256), blk(256);
  auto bench = [&](const char* name, auto launch){
    launch(); hipDeviceSynchronize();
    auto s = std::chrono::steady_clock::now();
    for (int r=0;r<5;r++) launch();
    hipDeviceSynchronize();
    auto e = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(e-s).count()/5.0;
    printf("BENCH %s %.4f GB/s (%.3f ms)\n", name, (n*5.0/1e9)/sec, sec*1000);
    fflush(stdout);
  };
  bench("cvt_e4m3", [&]{ cvt_e4m3<<<grid,blk>>>(din, dout, n); });
  bench("cvt_e5m2", [&]{ cvt_e5m2<<<grid,blk>>>(din, dout, n); });
  bench("cvt_chain", [&]{ cvt_chain<<<grid,blk>>>(din, dout, n, 0.0137f); });
  bench("expand_e4m3", [&]{ expand_e4m3<<<grid,blk>>>(dout, din, n); });
  hipMemcpy(hout, dout, n, hipMemcpyDeviceToHost);
  long sum=0; for (int i=0;i<1024;i++) sum += hout[i];
  printf("checksum %ld\n", sum);
  return 0;
}
#endif
'''
import os
WORK = os.path.expanduser('~/fp8codegen'); os.makedirs(WORK, exist_ok=True)
with open(f'{WORK}/cvt.cpp', 'w') as f: f.write('#include <chrono>\n' + SRC)
OBJDUMP = '/opt/rocm/bin/llvm-objdump'
if not os.path.exists(OBJDUMP):
    OBJDUMP = 'llvm-objdump'
res = {'n': 'codegen'}
def census(objpath, kname):
    p = run(f'{OBJDUMP} -d {objpath} 2>/dev/null')
    txt = p.stdout
    m = re.search(r'<_Z\w*' + kname + r'\w*>:', txt)
    if not m:
        m = re.search(re.escape(kname), txt)
        if not m: return None
    seg = txt[m.start():]
    nxt = re.search(r'\n\n[0-9a-f]+ <', seg[10:])
    if nxt: seg = seg[:nxt.start()+10]
    insns = re.findall(r'^\s*[0-9a-f]+:\s+(?:[0-9a-f]{4,8}\s+)*\s*([a-z][a-z0-9_\.]*)', seg, re.M)
    cvts = [i for i in insns if 'cvt' in i and ('fp8' in i or 'f8' in i)]
    return {'total_insns': len(insns), 'cvt_fp8_insns': len(cvts),
            'cvt_mnemonics': sorted(set(cvts)), 'all_cvt': len([i for i in insns if 'cvt' in i])}
for opt, tag in (('-O0', 'O0'), ('-O2', 'O2'), ('-O3', 'O3'), ('-O3 -ffast-math', 'O3fm')):
    o = f'{WORK}/cvt_{tag}.o'
    p = run(f'hipcc {opt} --offload-arch=gfx1201 -c {WORK}/cvt.cpp -o {o} -DNOBENCH 2>&1 | head -5', tmo=600)
    if not os.path.exists(o):
        hb(f'{tag} compile FAILED: {p.stdout[:200]}'); res[tag] = {'compile': 'FAIL'}; continue
    res[tag] = {k: census(o, k) for k in ('cvt_e4m3', 'cvt_e5m2', 'expand_e4m3', 'cvt_chain')}
    hb(f'{tag}: ' + json.dumps({k: (v or {}).get('total_insns') for k, v in res[tag].items()}))
for arch in ('gfx1100', 'gfx1030', 'gfx942'):
    o = f'{WORK}/cvt_{arch}.o'
    p = run(f'hipcc -O3 --offload-arch={arch} -c {WORK}/cvt.cpp -o {o} -DNOBENCH 2>&1 | head -5', tmo=600)
    res[arch] = ({'cvt_e4m3': census(o, 'cvt_e4m3'), 'cvt_chain': census(o, 'cvt_chain')}
                 if os.path.exists(o) else {'compile': 'FAIL', 'err': p.stdout[:200]})
    hb(f'{arch}: ' + json.dumps(res[arch])[:200])
# timed runs at O0 and O3
for opt, tag in (('-O0', 'O0'), ('-O3', 'O3')):
    exe = f'{WORK}/cvt_run_{tag}'
    p = run(f'hipcc {opt} --offload-arch=gfx1201 {WORK}/cvt.cpp -o {exe} 2>&1 | head -5', tmo=600)
    if not os.path.exists(exe):
        res[f'run_{tag}'] = {'compile': 'FAIL'}; continue
    env = dict(os.environ); env['ROCR_VISIBLE_DEVICES'] = '0'; env['TENSILE_AUTO_GSU_ALGO'] = '1'
    p = subprocess.run(exe, shell=True, capture_output=True, text=True, timeout=1200, env=env)
    benches = dict(re.findall(r'BENCH (\w+) ([\d\.]+) GB/s', p.stdout))
    res[f'run_{tag}'] = {'bench_GBps': benches, 'tail': p.stdout[-200:]}
    hb(f'run {tag}: {benches}')
P = os.path.expanduser('~/fp8-2000-run-out/lane_codegen.json')
with open(P, 'w') as f: json.dump(res, f, indent=1, default=str)
print('RESULT ' + json.dumps({k: (v.get('cvt_e4m3') if isinstance(v, dict) else v) for k, v in res.items() if k != 'n'}, default=str)[:1500], flush=True)
hb('DONE')
