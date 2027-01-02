import subprocess
def run(c,t=180):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"; A="~/src/FidelityFX-SDK/Kits/FidelityFX"
sec("PROTON x86_64 REDOWNLOAD (detached)")
print(run(f"rm -f {W}/proton-ge.tar.gz; nohup curl -sL -o {W}/proton-ge.tar.gz https://github.com/GloriousEggroll/proton-ge-custom/releases/download/GE-Proton11-19/GE-Proton11-19-x86_64.tar.gz > {W}/proton-dl.log 2>&1 & echo LAUNCHED_EXPECT_599002993"))
sec("LLVM-MINGW EXTRACT")
print(run(f"cd {W} && test $(stat -c%s llvm-mingw.tar.xz) = 83303760 && rm -rf llvm-mingw && mkdir llvm-mingw && tar -xf llvm-mingw.tar.xz -C llvm-mingw --strip-components=1 && echo EXTRACTED && ./llvm-mingw/bin/x86_64-w64-mingw32-clang --version | head -2 && ls llvm-mingw/bin | grep -E 'clang|lld' | head -6"))
sec("CREATE DESC UPSCALE STRUCT")
print(run(f"grep -n 'struct ffxCreateContextDescUpscale' {A}/upscalers/include/ffx_upscale.h; sed -n '/struct ffxCreateContextDescUpscale/,/^}};/p' {A}/upscalers/include/ffx_upscale.h | head -35"))
sec("DISPATCH DESC UPSCALE STRUCT")
print(run(f"sed -n '/struct ffxDispatchDescUpscale/,/^}};/p' {A}/upscalers/include/ffx_upscale.h | head -50"))
sec("BACKEND VK DESC")
print(run(f"grep -n 'BackendVK' {A}/api/include/vk/ffx_api_vk.h | head; sed -n '/struct ffxCreateBackendVKDesc/,/^}};/p' {A}/api/include/vk/ffx_api_vk.h | head -22"))
sec("GETVERSIONS + PROVIDER VERSION (ffx_api.h 85-131)")
print(run(f"sed -n '85,131p' {A}/api/include/ffx_api.h"))
sec("DESC TYPE CONSTANTS")
print(run(f"grep -n 'FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE\\|FFX_API_QUERY_DESC_TYPE_GET_VERSIONS\\|FFX_API_EFFECT_ID_UPSCALE\\|FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_PROVIDER_VERSION' {A}/api/include/ffx_api_types.h {A}/api/include/ffx_api.h {A}/upscalers/include/ffx_upscale.h 2>/dev/null | head -12"))
print("[done] fsr-hdrrecon2", flush=True)
import time; time.sleep(10)
