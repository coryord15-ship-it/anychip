import subprocess
def run(c,t=240):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
SDK="~/src/FidelityFX-SDK"
sec("SIGNEDBIN FILE TYPES")
print(run(f"file {SDK}/Kits/FidelityFX/signedbin/*.dll; ls -la {SDK}/Kits/FidelityFX/signedbin/"))
sec("UPSCALERS DIR")
print(run(f"find {SDK}/Kits/FidelityFX/upscalers -maxdepth 3 | head -40; echo ---API-INCLUDE---; ls {SDK}/Kits/FidelityFX/api/include; ls {SDK}/Kits/FidelityFX/api/include/ffx* 2>/dev/null | head"))
sec("SUPER-RESOLUTION-ML DOC (INT8/RDNA/Linux lines)")
print(run(f"grep -n -i -E 'int8|rdna|linux|vulkan|require|support' {SDK}/Kits/FidelityFX/docs/techniques/super-resolution-ml.md | head -50"))
sec("FSR SAMPLE PLATFORM SUPPORT")
print(run(f"ls {SDK}/Samples/Upscalers/FidelityFX_FSR; echo ---; grep -rn -i -E 'linux|win32|windows' {SDK}/Samples/Upscalers/FidelityFX_FSR/CMakeLists.txt 2>/dev/null | head; echo ---README---; head -60 {SDK}/Samples/Upscalers/FidelityFX_FSR/readme.md 2>/dev/null; ls {SDK}/Samples/Upscalers/FidelityFX_FSR/*.md 2>/dev/null"))
sec("CAULDRON2 LINUX SUPPORT")
print(run(f"grep -rn -i 'linux' {SDK}/Kits/Cauldron2/README.md 2>/dev/null | head -5; ls {SDK}/Kits/Cauldron2 | head; grep -rn 'CMAKE_SYSTEM_NAME' {SDK}/Samples/Upscalers/FidelityFX_FSR/CMakeLists.txt 2>/dev/null | head -3"))
sec("OPTISCALER EXTRACT VIA VENV")
print(run("python3 -m venv ~/fsr-work/venv7z 2>&1 | tail -1; ~/fsr-work/venv7z/bin/pip install -q py7zr 2>&1 | tail -1; ~/fsr-work/venv7z/bin/python -c \"import py7zr; py7zr.SevenZipFile('~/fsr-work/Optiscaler_0.9.5.7z','r').extractall('~/fsr-work/optiscaler-0.9.5'); print('EXTRACT_OK')\" 2>&1 | tail -2; find ~/fsr-work/optiscaler-0.9.5 -maxdepth 2 | head -50", t=300))
sec("CROSS-COMPILE / WINE AVAILABILITY")
print(run("sudo -n true 2>&1; echo sudo_rc=$?; which x86_64-w64-mingw32-gcc wine wine64 2>/dev/null; apt-cache policy wine64 gcc-mingw-w64-x86-64 2>/dev/null | grep -E '^[a-z]|Candidate' | head -8"))
print("[done] fsr-sdkrecon2", flush=True)
import time; time.sleep(10)
