#!/usr/bin/env python3
"""Stage E: prove the from-source rocBLAS actually works
on the iGPU, two layers.
(1) Raw SGEMM smoke: tiny rocblas program linked against
    the SIDE install, run on the iGPU (HIP_VISIBLE_DEVICES
    =2), result checked against CPU float math.
(2) The real canary: patched llama-bench, gpt-oss on the
    iGPU, manager flag ON, LD_LIBRARY_PATH at the side
    install - with an ldd proof that the bench process
    resolves librocblas to the side prefix. Canary first;
    full bench only if the canary generates.
Clean gate before anything loads."""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
PFX = "~/rocblas-gfx1036-install"
BIN = "~/src/llama.cpp/build-hip-mgr/bin/llama-bench"
MODEL = "~/.lmstudio/models/lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf"

def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def gpu_used(idx):
    rc, out = run(f"rocm-smi --showmeminfo vram 2>/dev/null | sed -n 's/.*GPU\\[{idx}\\].*Used Memory.*: \\([0-9]*\\).*/\\1/p' | head -1", 30)
    try:
        return int(out)
    except Exception:
        return -1

u0, u1, u2 = gpu_used(0), gpu_used(1), gpu_used(2)
procs = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -3", 30)[1]
clean = (0 <= u0 < 1_500_000_000) and (0 <= u1 < 500_000_000) and (0 <= u2 < 500_000_000) and not procs
print(f"BASELINE gpu0={u0} gpu1={u1} gpu2={u2} procs=[{procs}] CLEAN_GATE: {'PASS' if clean else 'DIRTY'}", flush=True)
if not clean:
    print("DONE_STAGE_E", flush=True)
    raise SystemExit(0)

# --- (1) raw SGEMM smoke ---
src = r'''
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
int main() {
    rocblas_handle h; if (rocblas_create_handle(&h) != rocblas_status_success) { printf("HANDLE_FAIL\n"); return 1; }
    const int M = 512, N = 512, K = 512;
    std::vector<float> A(M*K), B(K*N), C(M*N), R(M*N);
    for (int i = 0; i < M*K; i++) A[i] = ((i * 7) % 13 - 6) * 0.125f;
    for (int i = 0; i < K*N; i++) B[i] = ((i * 5) % 11 - 5) * 0.125f;
    for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) { double s = 0; for (int k = 0; k < K; k++) s += (double)A[i*K+k] * B[k*N+j]; R[i*N+j] = (float)s; }
    float *dA, *dB, *dC;
    hipMalloc(&dA, A.size()*4); hipMalloc(&dB, B.size()*4); hipMalloc(&dC, C.size()*4);
    hipMemcpy(dA, A.data(), A.size()*4, hipMemcpyHostToDevice);
    hipMemcpy(dB, B.data(), B.size()*4, hipMemcpyHostToDevice);
    const float alpha = 1.0f, beta = 0.0f;
    auto st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &alpha, dA, M, dB, K, &beta, dC, M);
    if (st != rocblas_status_success) { printf("SGEMM_STATUS %d\n", (int)st); return 2; }
    hipMemcpy(C.data(), dC, C.size()*4, hipMemcpyDeviceToHost);
    // rocblas is column-major: C was computed as A^T-layout equivalent; compare against transpose-aware reference
    double maxerr = 0; long bad = 0;
    for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) { double e = fabs((double)C[j*M+i] - R[i*N+j]); if (e > maxerr) maxerr = e; if (e > 1e-2) bad++; }
    printf("SGEMM_512 maxerr=%.6g bad=%ld\n", maxerr, bad);
    return 0;
}
'''
sp = os.path.join(WORK, "sgemm1036.cpp")
with open(sp, "w") as f:
    f.write(src)
rc, out = run(f"/opt/rocm/bin/amdclang++ -O2 -I/opt/rocm/include {sp} -o {WORK}/sgemm1036 -L{PFX}/lib -lrocblas -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,{PFX}/lib 2>&1 | tail -3", 300)
print(f"SMOKE_BUILD rc={rc}: " + out[:300], flush=True)
if rc == 0:
    rc, out = run(f"LD_LIBRARY_PATH={PFX}/lib timeout 240 {WORK}/sgemm1036 2>&1 | grep -av TensileLibrary | tail -3",
                  280, {"HIP_VISIBLE_DEVICES": "2"})
    print(f"SMOKE_RUN rc={rc}: " + out.replace("\n", " | ")[:400], flush=True)
    print("SMOKE_LDD: " + run(f"LD_LIBRARY_PATH={PFX}/lib ldd {WORK}/sgemm1036 | grep rocblas", 30)[1], flush=True)

# --- (2) llama canary ---
print("BENCH_LDD: " + run(f"LD_LIBRARY_PATH={PFX}/lib ldd {BIN} | grep -E 'rocblas|hipblas'", 30)[1].replace("\n", " | "), flush=True)

def bench(args, logname, cap, label, extra_env):
    e = dict(os.environ)
    e["PATH"] = "/opt/rocm/bin:" + e.get("PATH", "")
    e.update(extra_env)
    logpath = os.path.join(WORK, logname)
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(f"timeout {cap} {BIN} -m {MODEL} {args}", shell=True, stdout=lf, stderr=subprocess.STDOUT, env=e)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap + 20:
                p.kill()
                break
            print(f"PROGRESS {label} {int(el)}s igpu_used={gpu_used(2)}", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    print(f"{label}_RC: {p.returncode} elapsed={int(time.time()-t0)}s", flush=True)
    txt = open(logpath).read()
    keep = [l for l in txt.splitlines() if "TensileLibrary" not in l][-8:]
    print(f"{label}_TAIL: " + " | ".join(keep)[:800], flush=True)
    return txt

env2 = {"HIP_VISIBLE_DEVICES": "2", "GGML_MGR_IGPU": "1", "LD_LIBRARY_PATH": f"{PFX}/lib"}
canary = bench("-ngl 99 -p 32 -n 8", "mgr-e-canary.log", 400, "E_CANARY", env2)
if "t/s" in canary and "Aborted" not in canary:
    bench("-ngl 99 -p 128 -n 32", "mgr-e-full.log", 600, "E_FULL", env2)
else:
    print("E_FULL_SKIPPED: canary did not generate", flush=True)
print("DONE_STAGE_E", flush=True)
