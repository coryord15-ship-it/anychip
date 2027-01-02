import subprocess, threading, time, os, json
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
def run(cmd,t=120):
    try:
        pr=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=t)
        return pr.returncode, pr.stdout+"\n"+pr.stderr
    except Exception as e:
        return -99, str(e)
for label,cmd in [
 ("ls_model","ls -lh /mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/"),
 ("ls_bin","ls -lh ~/wave4-llama/build/bin/ 2>&1; ls ~/wave4-llama/ | head -50"),
 ("git","cd ~/wave4-llama && git rev-parse HEAD 2>&1; git log --oneline -1 2>&1; ls -la .git 2>&1 | head"),
 ("cmake_cache","grep -i -E 'GGML_HIP|GGML_VULKAN|CMAKE_BUILD_TYPE' ~/wave4-llama/build/CMakeCache.txt 2>&1 | head -20"),
 ("vulkaninfo","which vulkaninfo; vulkaninfo --summary 2>&1 | head -100"),
 ("vram","/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i used"),
 ("disk","df -h ~ /mnt/nvme-stage | head"),
 ("nproc","nproc; free -g | head -3"),
 ("tokenize_help","~/wave4-llama/build/bin/llama-tokenize --help 2>&1 | head -40; ~/wave4-llama/build/bin/llama-cli --help 2>&1 | grep -i -E 'cache-type|flash|ctx-size|seed' | head -20"),
]:
    rc,out=run(cmd)
    print(f"=== {label} rc={rc} ===\n{out[:3000]}", flush=True)
print("RECON DONE", flush=True)
_stop=True
