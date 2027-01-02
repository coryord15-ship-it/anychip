import subprocess
def sh(cmd, t=180):
    pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (pr.stdout + pr.stderr).strip()
S = '~/wave4-llama/src/ggml/src'
print(sh(f"ls {S}/ | head -30; find {S} -name '*hip*' -maxdepth 3 | head -20"), flush=True)
print(sh(f"grep -rn 'hipblasLtMatmul\\|hipblasSetWorkspace\\|cublasSetWorkspace' {S}/ggml-cuda/ 2>/dev/null | head -8"), flush=True)
print(sh(f"grep -rn 'workspace' {S}/ggml-cuda/ggml-cuda.cu 2>/dev/null | grep -i -e 'pool' -e 'size' -e 'alloc' | head -12"), flush=True)
print(sh(f"grep -rn 'GGML_CUDA.*WORKSPACE\\|WORKSPACE_SIZE\\|workspace_size' {S}/ggml-cuda/*.h {S}/ggml-cuda/*.cu 2>/dev/null | head -8"), flush=True)
print("G4B DONE", flush=True)
