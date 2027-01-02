#!/usr/bin/env python3
"""SGEMM check, round 2: the round-1 harness compared the
device result against the WRONG reference product (row-major
A*B, while rocblas computes in column-major from the raw
buffers - the same harness trap that bit the 5700 work,
where the library was innocent). This harness defines the
reference exactly as rocblas sees the buffers:
ref(i,j) = sum_k bufA[i + k*M] * bufB[k + j*K], compared
against bufC[i + j*M]. No transpose reasoning to get wrong.
Also prints 3 spot elements computed both ways."""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PFX = "~/rocblas-gfx1036-install"

def run(cmd, timeout=300, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

src = r'''
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
int main() {
    rocblas_handle h; if (rocblas_create_handle(&h) != rocblas_status_success) { printf("HANDLE_FAIL\n"); return 1; }
    const int M = 512, N = 512, K = 512;
    std::vector<float> A(M*K), B(K*N), C(M*N);
    for (int i = 0; i < M*K; i++) A[i] = ((i * 7) % 13 - 6) * 0.125f;
    for (int i = 0; i < K*N; i++) B[i] = ((i * 5) % 11 - 5) * 0.125f;
    float *dA, *dB, *dC;
    hipMalloc(&dA, A.size()*4); hipMalloc(&dB, B.size()*4); hipMalloc(&dC, C.size()*4);
    hipMemcpy(dA, A.data(), A.size()*4, hipMemcpyHostToDevice);
    hipMemcpy(dB, B.data(), B.size()*4, hipMemcpyHostToDevice);
    const float alpha = 1.0f, beta = 0.0f;
    auto st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &alpha, dA, M, dB, K, &beta, dC, M);
    if (st != rocblas_status_success) { printf("SGEMM_STATUS %d\n", (int)st); return 2; }
    hipMemcpy(C.data(), dC, C.size()*4, hipMemcpyDeviceToHost);
    double maxerr = 0; long bad = 0;
    for (int j = 0; j < N; j++) for (int i = 0; i < M; i++) {
        double s = 0; for (int k = 0; k < K; k++) s += (double)A[i + k*M] * B[k + j*K];
        double e = fabs((double)C[i + j*M] - s);
        if (e > maxerr) maxerr = e;
        if (e > 1e-2) bad++;
    }
    printf("SGEMM512_REF2 maxerr=%.6g bad=%ld of %d\n", maxerr, bad, M*N);
    int spots[3][2] = {{0,0},{17,29},{511,511}};
    for (auto &sp : spots) {
        int i = sp[0], j = sp[1];
        double s = 0; for (int k = 0; k < K; k++) s += (double)A[i + k*M] * B[k + j*K];
        printf("SPOT i=%d j=%d dev=%.6f ref=%.6f\n", i, j, C[i + j*M], s);
    }
    return 0;
}
'''
sp = os.path.join(WORK, "sgemm1036b.cpp")
with open(sp, "w") as f:
    f.write(src)
rc, out = run(f"/opt/rocm/bin/amdclang++ -x hip --offload-arch=gfx1036 -O2 -I/opt/rocm/include {sp} -o {WORK}/sgemm1036b -L{PFX}/lib -lrocblas -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,{PFX}/lib 2>&1 | tail -3", 300)
print(f"BUILD rc={rc}: " + out[:300], flush=True)
if rc == 0:
    print("LDD: " + run(f"LD_LIBRARY_PATH={PFX}/lib ldd {WORK}/sgemm1036b | grep rocblas", 30)[1], flush=True)
    rc, out = run(f"LD_LIBRARY_PATH={PFX}/lib timeout 240 {WORK}/sgemm1036b 2>&1 | grep -av TensileLibrary | tail -6",
                  280, {"HIP_VISIBLE_DEVICES": "2"})
    print(f"RUN rc={rc}:\n" + out[:700], flush=True)
print("DONE_SGEMM_REF2", flush=True)
