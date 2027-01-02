import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
sec("DISK + LLAMA CHECK (fixed syntax)")
print(run("df -h /home | tail -1; echo ---; pgrep -a llama-server || echo NO_LLAMA_SERVER; pgrep -a llama || echo NO_LLAMA_ANY"))
sec("ARCHIVE TOOLS")
print(run("which curl wget 7z 7za unzip tar xz; echo end"))
sec("FIDELITYFX SDK TAGS (ls-remote, tail)")
print(run("timeout 90 git ls-remote --tags https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git 2>&1 | tail -25", t=120))
sec("OPTISCALER v0.9.5 RELEASE ASSETS (GitHub API)")
print(run("timeout 60 curl -s https://api.github.com/repos/optiscaler/OptiScaler/releases/tags/v0.9.5 | python3 -c \"import json,sys; d=json.load(sys.stdin); print('tag:', d.get('tag_name'), '| name:', d.get('name'), '| published:', d.get('published_at')); [print(a['name'], a['size'], a['browser_download_url']) for a in d.get('assets',[])]\" 2>&1 | head -30", t=90))
sec("OPTISCALER LATEST (fallback info)")
print(run("timeout 60 curl -s https://api.github.com/repos/optiscaler/OptiScaler/releases/latest | python3 -c \"import json,sys; d=json.load(sys.stdin); print('tag:', d.get('tag_name'), '| published:', d.get('published_at'))\" 2>&1 | head -5", t=90))
print("[done] fsr-acquire-design", flush=True)
import time; time.sleep(10)
