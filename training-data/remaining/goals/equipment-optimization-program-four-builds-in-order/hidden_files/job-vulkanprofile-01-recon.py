import subprocess, os, glob
def run(c, t=60):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return "ERR " + str(e)
print("[hb] vulkanprofile recon start")
B = "~/src/llama.cpp/build-vulkan/bin"
print("BINARIES", run(f"ls -la {B}/llama-server {B}/llama-bench {B}/llama-cli 2>&1"))
h = run(f"{B}/llama-server --help 2>&1 | grep -E 'n-cpu-moe|ctk|ctv|ngl|host|port' | head -20")
print("HELP_FLAGS\n" + h)
print("LISTDEV_PIN0\n" + run(f"GGML_VK_VISIBLE_DEVICES=0 {B}/llama-bench --list-devices 2>&1 | head -10", 90))
print("LISTDEV_PIN1\n" + run(f"GGML_VK_VISIBLE_DEVICES=1 {B}/llama-bench --list-devices 2>&1 | head -10", 90))
print("MODELS_05B\n" + run("ls -la ~/q1/models/*/ 2>/dev/null | head -30; find ~/q1 ~/models -iname '*0.5B*.gguf' 2>/dev/null | head; grep -rhoE '~/[^ \"]*0\\.5B[^ \"]*\\.gguf' ~/vulkan-compare/recon.txt 2>/dev/null | head -3"))
print("QTIP_HIP_SERVER", run("pgrep -af llama-server || echo none"))
print("HEALTH_8080", run("curl -s -m 5 http://127.0.0.1:8080/health || echo no-answer"))
print("[hb] vulkanprofile recon done")
