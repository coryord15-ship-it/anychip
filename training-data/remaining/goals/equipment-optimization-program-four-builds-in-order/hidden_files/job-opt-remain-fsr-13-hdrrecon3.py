import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"; A="~/src/FidelityFX-SDK/Kits/FidelityFX"
sec("PROTON SIZE")
print(run(f"ls -la {W}/proton-ge.tar.gz; pgrep -a curl || echo NO_CURL"))
sec("VK DEVICECONTEXT + BACKEND TYPE")
print(run(f"sed -n '30,80p' {A}/api/include/vk/ffx_api_vk.h"))
sec("RESOURCE STATES")
print(run(f"grep -rn 'FFX_API_RESOURCE_STATE_' {A}/api/include/ffx_api_types.h {A}/api/include/vk/ffx_api_vk.h | head -12; grep -n 'FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK' {A}/api/include/vk/ffx_api_vk.h"))
sec("CREATE DESC UPSCALE (head 32)")
print(run(f"sed -n '/struct ffxCreateContextDescUpscale/,/^}};/p' {A}/upscalers/include/ffx_upscale.h | head -32"))
sec("DISPATCH DESC UPSCALE (head 30)")
print(run(f"sed -n '/^struct ffxDispatchDescUpscale$/,/^}};/p' {A}/upscalers/include/ffx_upscale.h | head -30"))
print("[done] fsr-hdrrecon3", flush=True)
import time; time.sleep(10)
