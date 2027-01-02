import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
S = "~/wave4-llama/src"
print(sh(f"sed -n '3420,3460p' {S}/ggml/src/ggml.c"))
print(sh(f"grep -n 'ggml_can_mul_mat' {S}/ggml/src/ggml.c | head -3"))
print(sh(f"grep -n 'needs_scale\\|GGML_OP_MUL_MAT' {S}/ggml/src/ggml.c | head -10"))
