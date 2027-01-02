import subprocess
def run(c,t=240):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"; A="~/src/FidelityFX-SDK/Kits/FidelityFX"
sec("VK DEVICECONTEXT FIELDS (ffx_api_vk.h 45-70)")
print(run(f"sed -n '45,70p' {A}/api/include/vk/ffx_api_vk.h"))
sec("MESSAGE TYPEDEF + UPSCALER VERSION CONSTANTS")
print(run(f"grep -rn 'ffxApiMessage' {A}/api/include/ffx_api_types.h | head -3; grep -n 'FFX_UPSCALER_VERSION\\|CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION' {A}/upscalers/include/ffx_upscale.h | head -5"))
sec("SAMPLE USAGE FILES")
print(run(f"grep -rln 'ffxCreateContextDescUpscale' ~/src/FidelityFX-SDK/Samples ~/src/FidelityFX-SDK/Kits/Cauldron2 2>/dev/null | head -5"))
sec("PROTON EXTRACT + WINE SMOKE")
print(run(f"cd {W} && SZ=$(stat -c%s proton-ge.tar.gz); echo SIZE $SZ; if [ $SZ = 599002993 ]; then rm -rf proton-ge && mkdir proton-ge && tar -xzf proton-ge.tar.gz -C proton-ge --strip-components=1 && echo EXTRACTED && ls proton-ge/files/bin | head -6; fi", t=300))
print(run(f"export WINEPREFIX={W}/pfx0 WINEDEBUG=-all; timeout 240 {W}/proton-ge/files/bin/wine --version 2>&1 | tail -2; echo wine_rc=$?", t=280))
print("[done] fsr-hdrrecon4", flush=True)
import time; time.sleep(10)
