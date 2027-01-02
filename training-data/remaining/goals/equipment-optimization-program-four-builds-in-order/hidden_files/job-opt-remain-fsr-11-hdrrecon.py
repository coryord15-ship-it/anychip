import subprocess
def run(c,t=180):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"
sec("DOWNLOADS STATE")
print(run(f"ls -la {W}/*.tar.gz {W}/*.tar.xz 2>/dev/null; pgrep -a curl || echo NO_CURL_RUNNING; echo expect proton=599002993 llvm=83303760"))
sec("EXTRACT LLVM-MINGW + CLANG CHECK")
print(run(f"cd {W} && if [ -s llvm-mingw.tar.xz ] && ! pgrep -f 'curl.*llvm-mingw' >/dev/null; then rm -rf llvm-mingw && mkdir llvm-mingw && tar -xf llvm-mingw.tar.xz -C llvm-mingw --strip-components=1 && echo EXTRACTED; fi; ls {W}/llvm-mingw/bin 2>/dev/null | head -5; {W}/llvm-mingw/bin/x86_64-w64-mingw32-clang --version 2>&1 | head -2"))
sec("VULKAN-HEADERS CLONE (small)")
print(run(f"cd {W} && if [ -d Vulkan-Headers ]; then echo EXISTS; else timeout 120 git clone -q --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git && echo CLONED; fi; ls Vulkan-Headers/include/vulkan | head -8", t=150))
sec("FFX_UPSCALE.H — VERSIONS + FLAGS")
A="~/src/FidelityFX-SDK/Kits/FidelityFX"
print(run(f"grep -n -E 'FFX_UPSCALE_VERSION|FFX_UPSCALE_ENABLE' {A}/upscalers/include/ffx_upscale.h | head -30"))
sec("FFX_UPSCALE.H — CREATE DESC STRUCT")
print(run(f"sed -n '/typedef struct FfxCreateContextDescUpscale/,/FfxCreateContextDescUpscale;/p' {A}/upscalers/include/ffx_upscale.h | head -40"))
sec("FFX_API_VK.H — BACKEND DESC + RESOURCE")
print(run(f"grep -n -E 'typedef struct|FfxApi|VKAPI|ffxCreateResourceVK|ffxRegisterResourceVK' {A}/api/include/vk/ffx_api_vk.h | head -30; echo ---; sed -n '/typedef struct FfxCreateBackendVKDesc/,/FfxCreateBackendVKDesc;/p' {A}/api/include/vk/ffx_api_vk.h | head -25"))
sec("FFX_API.H — ENTRY POINTS + RETURN CODES")
print(run(f"grep -n -E 'ffxCreateContext|ffxDispatch|ffxQuery|ffxDestroyContext|FFX_OK|FFX_ERROR' {A}/api/include/ffx_api.h | head -25; grep -n -E 'FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK|CREATE_CONTEXT_DESC_TYPE_UPSCALE' {A}/api/include/ffx_api_types.h | head"))
print("[done] fsr-hdrrecon", flush=True)
import time; time.sleep(10)
