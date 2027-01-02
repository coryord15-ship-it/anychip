import subprocess
def run(c,t=240):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"
sec("7ZZ STATIC + FULL OPTISCALER EXTRACT")
print(run(f"cd {W} && (test -f 7zz || (curl -sL -o 7z.tar.xz https://www.7-zip.org/a/7z2501-linux-x64.tar.xz && tar -xf 7z.tar.xz 7zz && rm 7z.tar.xz)) && ./7zz | head -2 && rm -rf optiscaler-0.9.5 && ./7zz x -y Optiscaler_0.9.5.7z -ooptiscaler-0.9.5 > extract.log 2>&1; tail -3 extract.log; echo ---FILES---; find optiscaler-0.9.5 -type f | sort | head -80", t=300))
sec("OPTISCALER.INI — FSR4 / WATERMARK / FFX KEYS")
print(run(f"grep -n -i -E 'fsr4|watermark|ffx|int8' {W}/optiscaler-0.9.5/OptiScaler.ini | head -40"))
sec("SETUP_LINUX.SH")
print(run(f"cat {W}/optiscaler-0.9.5/setup_linux.sh 2>/dev/null | head -60"))
sec("GE-PROTON LATEST (API) + LAUNCH DETACHED DOWNLOAD")
print(run("timeout 60 curl -s https://api.github.com/repos/GloriousEggroll/proton-ge-custom/releases/latest | python3 -c \"import json,sys; d=json.load(sys.stdin); print('tag:', d.get('tag_name')); [print(a['name'], a['size'], a['browser_download_url']) for a in d.get('assets',[]) if a['name'].endswith('.tar.gz')]\" 2>&1 | head -6", t=90))
print(run(f"cd {W} && URL=$(timeout 60 curl -s https://api.github.com/repos/GloriousEggroll/proton-ge-custom/releases/latest | python3 -c \"import json,sys; d=json.load(sys.stdin); print([a['browser_download_url'] for a in d.get('assets',[]) if a['name'].endswith('.tar.gz')][0])\") && echo URL $URL && nohup curl -sL -o proton-ge.tar.gz $URL > proton-dl.log 2>&1 & echo PROTON_CURL_LAUNCHED", t=120))
print("[done] fsr-optifull", flush=True)
import time; time.sleep(10)
