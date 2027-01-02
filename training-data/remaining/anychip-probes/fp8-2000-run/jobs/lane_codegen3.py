#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: LANE codegen study v3. v1: objdump census on fat binaries found
nothing. v2: label regex missed clang's trailing-comment label lines,
and `| head` pipes SIGPIPE-killed the timed-run link. v3: device-only
-S assembly, fixed regex, no output pipes. Same cells."""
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
#include <chrono>
__global__ void cvt_e4m3(const float* __restrict__ in, unsigned char* __restrict__ out, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) out[i] = __hip_fp8_e4m3(in[i]).__x;
}
#ifndef NOE5M2
__global__ void cvt_e5m2(const float* __restrict__ in, unsigned char* __restrict__ out, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) out[i] = __hip_fp8_e5m2(in[i]).__x;
}
#endif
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
#ifndef NOE5M2
  bench("cvt_e5m2", [&]{ cvt_e5m2<<<grid,blk>>>(din, dout, n); });
#endif
  bench("cvt_chain", [&]{ cvt_chain<<<grid,blk>>>(din, dout, n, 0.0137f); });
  bench("expand_e4m3", [&]{ expand_e4m3<<<grid,blk>>>(dout, din, n); });
  hipMemcpy(hout, dout, n, hipMemcpyDeviceToHost);
  long sum=0; for (int i=0;i<1024;i++) sum += hout[i];
  printf("checksum %ld\n", sum);
  return 0;
}
#endif
'''
WORK = os.path.expanduser('~/fp8codegen'); os.makedirs(WORK, exist_ok=True)
with open(f'{WORK}/cvt.cpp', 'w') as f: f.write(SRC)
res = {}
def census_s(spath, kname):
    txt = open(spath, errors='replace').read()
    # kernel label line carries a trailing comment in clang .s output
    m = re.search(r'(_Z\w*' + kname + r'\w*):[^\n]*\n(.*?)\bs_endpgm\b', txt, re.S)
    if not m: return None
    body = m.group(2)
    insns = []
    for line in body.splitlines():
        line = line.strip()
        mm = re.match(r'^([a-z][a-z0-9_\.]+)\b', line)
        if mm and not line.startswith('.'): insns.append(mm.group(1))
    cvts = [i for i in insns if 'cvt' in i and ('fp8' in i or 'f8' in i)]
    return {'total_insns': len(insns), 'cvt_fp8_insns': len(cvts),
            'cvt_mnemonics': sorted(set(cvts)), 'all_cvt': len([i for i in insns if 'cvt' in i])}
for opt, tag in (('-O0', 'O0'), ('-O2', 'O2'), ('-O3', 'O3'), ('-O3 -ffast-math', 'O3fm')):
    s = f'{WORK}/cvt_{tag}.s'
    p = run(f'hipcc {opt} --offload-arch=gfx1201 --cuda-device-only -S {WORK}/cvt.cpp -o {s} -DNOBENCH 2>&1', tmo=600)
    if not os.path.exists(s):
        res[tag] = {'compile': 'FAIL', 'err': (p.stdout + p.stderr)[:300]}; continue
    res[tag] = {k: census_s(s, k) for k in ('cvt_e4m3', 'cvt_e5m2', 'expand_e4m3', 'cvt_chain')}
    hb(f'{tag}: ' + json.dumps({k: (v or {}).get('total_insns') for k, v in res[tag].items()}))
for arch in ('gfx1100', 'gfx1030', 'gfx942'):
    s = f'{WORK}/cvt_{arch}.s'
    extra = ' -DNOE5M2' if arch == 'gfx942' else ''
    p = run(f'hipcc -O3 --offload-arch={arch} --cuda-device-only -S {WORK}/cvt.cpp -o {s} -DNOBENCH{extra} 2>&1', tmo=600)
    if os.path.exists(s):
        res[arch] = {'cvt_e4m3': census_s(s, 'cvt_e4m3'), 'cvt_chain': census_s(s, 'cvt_chain')}
    else:
        res[arch] = {'compile': 'FAIL', 'err': (p.stdout + p.stderr)[:300]}
    if arch == 'gfx942':
        p2 = run(f'hipcc -O3 --offload-arch=gfx942 --cuda-device-only -S {WORK}/cvt.cpp -o {WORK}/cvt_942full.s -DNOBENCH 2>&1', tmo=600)
        res['gfx942_e5m2_full'] = 'compiled' if os.path.exists(f'{WORK}/cvt_942full.s') else ('FAIL: ' + (p2.stdout + p2.stderr)[:250])
    hb(f'{arch}: ' + json.dumps(res[arch])[:220])
for opt, tag in (('-O0', 'O0'), ('-O3', 'O3')):
    exe = f'{WORK}/cvt_run_{tag}'
    p = run(f'hipcc {opt} --offload-arch=gfx1201 {WORK}/cvt.cpp -o {exe} 2>&1', tmo=600)
    if not os.path.exists(exe):
        res[f'run_{tag}'] = {'compile': 'FAIL', 'err': (p.stdout + p.stderr)[:300]}; continue
    env = dict(os.environ); env['ROCR_VISIBLE_DEVICES'] = '0'; env['TENSILE_AUTO_GSU_ALGO'] = '1'
    p = subprocess.run(exe, shell=True, capture_output=True, text=True, timeout=1200, env=env)
    benches = dict(re.findall(r'BENCH (\w+) ([\d\.]+) GB/s', p.stdout))
    res[f'run_{tag}'] = {'bench_GBps': benches, 'tail': p.stdout[-150:]}
    hb(f'run {tag}: {benches}')
P = os.path.expanduser('~/fp8-2000-run-out/lane_codegen3.json')
with open(P, 'w') as f: json.dump(res, f, indent=1, default=str)
print('RESULT ' + json.dumps({k: str(v)[:120] for k, v in res.items()}, default=str)[:1200], flush=True)
hb('DONE')
