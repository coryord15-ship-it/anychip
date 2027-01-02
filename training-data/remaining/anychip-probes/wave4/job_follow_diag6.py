import subprocess, threading, time, os
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(20); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
def run(cmd,t=120):
    try:
        pr=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=t)
        return pr.returncode, pr.stdout+"\n"+pr.stderr
    except Exception as e: return -99,str(e)
for label,cmd in [
 ("hf_ls","ls /mnt/nvme-stage/models/glimmer-1.5-hf/ | head -30"),
 ("venv_pkgs","~/torch211-venv/bin/pip list 2>/dev/null | grep -i -E 'token|transform|sentence|gguf|numpy'"),
 ("sys_pkgs","python3 -c \"import gguf; print(gguf.__file__)\" 2>&1; ls ~/wave4-llama/src/gguf-py/gguf/ | head -20"),
 ("tokenizers_try","~/torch211-venv/bin/python -c \"import tokenizers; print('tokenizers ok', tokenizers.__version__)\" 2>&1; ~/torch211-venv/bin/python -c \"import sentencepiece; print('spm ok')\" 2>&1"),
]:
    rc,out=run(cmd); print(f"=== {label} rc={rc} ===\n{out[:2000]}", flush=True)
print("DIAG6 DONE", flush=True)
_stop=True
