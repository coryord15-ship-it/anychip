import subprocess
def sh(cmd, t=120):
    pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (pr.stdout + pr.stderr).strip()
S = '~/wave4-llama/src/ggml/src/ggml-cuda'
print(sh(f"grep -rn 'cublas_workspace_sizes' {S} | head -8"), flush=True)
print(sh(f"grep -rn 'workspace' {S}/ggml-cuda.cu | head -15"), flush=True)
print("G4C DONE", flush=True)
