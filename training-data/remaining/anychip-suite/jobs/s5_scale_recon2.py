import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
S = "~/wave4-llama/src"
print(sh(f"sed -n '1330,1375p' {S}/src/llama-model-loader.cpp"))
print(sh(f"grep -rn 'f8_e4m3\\|F8_E4M3' {S}/src/llama-model-loader.cpp | head -6"))
print(sh(f"grep -rn 'scale' {S}/src/llama-arch.cpp | head -10"))
