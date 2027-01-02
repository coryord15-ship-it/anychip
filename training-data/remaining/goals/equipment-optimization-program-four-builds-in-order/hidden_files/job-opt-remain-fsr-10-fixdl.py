import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"
sec("KILL WRONG-ARCH CURL + RELAUNCH x86_64")
print(run(f"pkill -f 'curl.*proton-ge' ; sleep 2; rm -f {W}/proton-ge.tar.gz; nohup curl -sL -o {W}/proton-ge.tar.gz https://github.com/GloriousEggroll/proton-ge-custom/releases/download/GE-Proton11-19/GE-Proton11-19-x86_64.tar.gz > {W}/proton-dl.log 2>&1 & echo RELAUNCHED_X86_64_EXPECT_599002993"))
sec("LLVM-MINGW LATEST ASSET + LAUNCH DETACHED")
print(run("timeout 60 curl -s https://api.github.com/repos/mstorsjo/llvm-mingw/releases/latest | python3 -c \"import json,sys; d=json.load(sys.stdin); print('tag:', d.get('tag_name')); [print(a['name'], a['size'], a['browser_download_url']) for a in d.get('assets',[]) if 'ubuntu' in a['name'] and 'x86_64' in a['name'] and a['name'].endswith('.tar.xz')]\" 2>&1 | head -5", t=90))
print(run(f"URL=$(timeout 60 curl -s https://api.github.com/repos/mstorsjo/llvm-mingw/releases/latest | python3 -c \"import json,sys; d=json.load(sys.stdin); print([a['browser_download_url'] for a in d.get('assets',[]) if 'ubuntu' in a['name'] and 'x86_64' in a['name'] and a['name'].endswith('.tar.xz')][0])\") && echo URL $URL && nohup curl -sL -o {W}/llvm-mingw.tar.xz $URL > {W}/llvm-dl.log 2>&1 & echo LLVM_DL_LAUNCHED", t=120))
sec("FFX API HEADERS IN SDK")
print(run("find ~/src/FidelityFX-SDK/Kits/FidelityFX/api -name '*.h' | grep -v internal | head -30; echo ---; ls ~/src/FidelityFX-SDK/Kits/FidelityFX/upscalers/include/ 2>/dev/null; ls ~/src/FidelityFX-SDK/Kits/FidelityFX/upscalers/ 2>/dev/null"))
sec("FFX EXPORTS IN OPTISCALER VK DLL (strings)")
print(run(f"strings -a {W}/optiscaler-0.9.5/amd_fidelityfx_vk.dll | grep -E '^ffx[A-Z]' | sort -u | head -20; echo ---LOADER---; strings -a ~/src/FidelityFX-SDK/Kits/FidelityFX/signedbin/amd_fidelityfx_loader_vk.dll | grep -E '^ffx[A-Z]' | sort -u | head -20"))
print("[done] fsr-fixdl", flush=True)
import time; time.sleep(10)
