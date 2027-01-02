import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
S = "~/wave4-llama/src"
print(sh(f"grep -rn 'requires a weight scale' {S}/src {S}/ggml/src 2>/dev/null | head -3"))
print(sh(f"grep -rn 'weight scale' {S}/src/llama-model.cpp | head -8"))
print(sh(f"grep -rn '\\.scale' {S}/src/llama-model.cpp | head -12"))
print(sh(f"grep -rn 'F8_E4M3' {S}/src/llama-model.cpp | head -8"))
print(sh(f"grep -rn 'scale' {S}/convert_hf_to_gguf.py | grep -i 'fp8\\|f8' | head -8"))
