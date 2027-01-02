import subprocess
def run(cmd, timeout=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print(run("grep -rn 'HIP_R_32F\\|HIPBLAS_R_32F\\|HIP_R_64F\\|HIPBLAS_R_64F\\|HIP_R_16F' ~/hipblaslt-gfx1010-install/include/ | head -n 15"), flush=True)
print(run("grep -rn 'COMPUTE_32F\\|COMPUTE_64F\\|COMPUTE_32F_FAST' ~/hipblaslt-gfx1010-install/include/ | head -n 10"), flush=True)
print(run("grep -rn 'hipblasLtMatmulDescCreate\\|hipblasLtMatmulAlgoGetHeuristic\\|hipblasLtMatmulPreferenceSetAttribute\\|HIPBLASLT_MATMUL_PERF_MAX_WORKSPACE' ~/hipblaslt-gfx1010-install/include/ | head -n 15"), flush=True)
print(run("grep -rn 'typedef.*hipblasDatatype_t\\|hipblasDatatype_t;' ~/hipblaslt-gfx1010-install/include/ /opt/rocm-7.2.4/include/hipblas* 2>/dev/null | head"), flush=True)
print("DONE_STAGE3_JOBD2", flush=True)
