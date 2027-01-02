import subprocess, base64, os
def run(c,t=300):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f'TIMEOUT after {t}s: {c[:80]}'
def sec(t): print(f'\n===== {t} =====', flush=True)
W="~/fsr-work"; A="~/src/FidelityFX-SDK/Kits/FidelityFX"
os.makedirs(W+"/host", exist_ok=True)
B64 = (
    "TRAINING_PAYLOAD payloads/e73599a619434b28.b64.txt" +
    "TRAINING_PAYLOAD payloads/3a54fa0ab677951b.b64.txt" +
    "TRAINING_PAYLOAD payloads/6018fd78b3bc63f0.b64.txt" +
    "TRAINING_PAYLOAD payloads/09696fd6e90ae4a4.b64.txt" +
    "TRAINING_PAYLOAD payloads/e6b5234a2a486db3.b64.txt" +
    "TRAINING_PAYLOAD payloads/17b66808de869c9b.b64.txt" +
    "TRAINING_PAYLOAD payloads/2d00aea7d04e17ab.b64.txt" +
    "")
open(W+"/host/fsr-host.cpp","wb").write(base64.b64decode(B64))
print("SRC_BYTES", os.path.getsize(W+"/host/fsr-host.cpp"), flush=True)
sec("MINGW CHECK/EXTRACT")
print(run(f"ls {W}/llvm-mingw/bin 2>/dev/null | head -4; [ -x {W}/llvm-mingw/bin/x86_64-w64-mingw32-clang++ ] || (cd {W} && tar -xJf llvm-mingw.tar.xz && mv llvm-mingw-* llvm-mingw 2>/dev/null; ls {W}/llvm-mingw/bin | head -4)"))
sec("CONSTANT CHECKS")
print(run(f"grep -n 'OVERRIDE_VERSION' {A}/api/include/ffx_api.h | head -3; grep -rn 'typedef.*ffxApiMessage' {A}/api/include/*.h | head -2; grep -n 'FFX_API_RESOURCE_USAGE' {A}/api/include/vk/ffx_api_vk.h | head -6"))
sec("COMPILE")
print(run(f"{W}/llvm-mingw/bin/x86_64-w64-mingw32-clang++ -O1 -static-libgcc -static-libstdc++ -I{W}/Vulkan-Headers/include -I{A}/api/include -I{A}/upscalers/include {W}/host/fsr-host.cpp -o {W}/host/fsrhost.exe 2>&1 | tail -c 5500; ls -la {W}/host/"))
print("[done] fsr-hostbuild", flush=True)
import time; time.sleep(10)
