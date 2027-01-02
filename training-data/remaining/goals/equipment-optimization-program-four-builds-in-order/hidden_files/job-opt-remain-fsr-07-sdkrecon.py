import subprocess
def run(c,t=240):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
SDK="~/src/FidelityFX-SDK"
sec("SDK TOP + KITS")
print(run(f"ls {SDK}; echo ---KITS---; ls {SDK}/Kits; echo ---KIT-FFX---; ls {SDK}/Kits/FidelityFX 2>/dev/null | head -30; echo ---SAMPLES---; ls {SDK}/Samples; echo ---TOOLS---; ls {SDK}/Tools 2>/dev/null | head"))
sec("FSR4 HUNT IN TREE")
print(run(f"find {SDK} -iname '*fsr4*' 2>/dev/null | head -40; echo ---; find {SDK} -iname '*upscal*' -maxdepth 4 2>/dev/null | head -20"))
sec("INT8 MENTIONS NEAR FSR")
print(run(f"grep -ril 'int8' {SDK}/Kits/FidelityFX --include='*.h' --include='*.md' 2>/dev/null | head -20; echo ---; grep -rn 'FFX_FSR4' {SDK}/Kits/FidelityFX/api/include 2>/dev/null | head -5; ls {SDK}/Kits/FidelityFX/api 2>/dev/null"))
sec("PREBUILT LIBS")
print(run(f"find {SDK} \\( -name '*.so' -o -name '*.dll' -o -name '*.a' \\) 2>/dev/null | head -30; echo ---; du -sh {SDK}/Kits/* 2>/dev/null"))
sec("SAMPLES LIST (upscaling + all)")
print(run(f"ls {SDK}/Samples/* 2>/dev/null | head -60"))
sec("OPTISCALER EXTRACT (py7zr via pip --user)")
print(run("python3 -m pip install --user -q py7zr 2>&1 | tail -2; python3 -c \"import py7zr; py7zr.SevenZipFile('~/fsr-work/Optiscaler_0.9.5.7z','r').extractall('~/fsr-work/optiscaler-0.9.5'); print('EXTRACT_OK')\" 2>&1 | tail -3; ls ~/fsr-work/optiscaler-0.9.5 | head -30", t=300))
print("[done] fsr-sdkrecon", flush=True)
import time; time.sleep(10)
