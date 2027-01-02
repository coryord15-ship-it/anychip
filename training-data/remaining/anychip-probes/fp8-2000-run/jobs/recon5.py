import subprocess
def sh(cmd, t=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("== eval-callback / gguf-py ==", flush=True)
print(sh("ls ~/wave4-llama/examples/ | grep -iE 'eval|debug'; ls ~/wave4-llama/gguf-py/gguf 2>/dev/null | head -5"), flush=True)
print("== tokenizers/transformers anywhere ==", flush=True)
print(sh("for v in ~/*venv* ~/venv-torch-build; do echo \"-- $v\"; $v/bin/pip list 2>/dev/null | grep -iE '^(tokenizers|transformers|safetensors|torch) ' ; done"), flush=True)
print("== ggml-vulkan fp8 ==", flush=True)
print(sh("grep -ril 'f8e4m3\\|float8\\|F8E4M3' ~/wave4-llama-vk/ggml/src/ggml-vulkan/ 2>/dev/null | head -5; grep -rn 'GGML_TYPE_F8' ~/wave4-llama-vk/ggml/include/ggml.h | head -3"), flush=True)
print("== fp8 hammer harness on PC ==", flush=True)
print(sh("ls ~/fp8-hammer/ 2>/dev/null | head; ls ~/fp8-hammer/harness 2>/dev/null | head"), flush=True)
print("== ram/disk ==", flush=True)
print(sh("free -g | head -2; df -h ~ /mnt/nvme-stage | tail -2"), flush=True)
print("RECON5 DONE", flush=True)
