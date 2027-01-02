import subprocess, threading, time, os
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
 ("ls_wave4","ls -la ~/wave4-llama/; echo ---; ls ~/wave4-llama/src | head -60; echo ---; ls ~/wave4-llama/src/CMakeLists.txt ~/wave4-llama/src/ggml 2>&1 | head"),
 ("src_ls","ls ~/wave4-llama/src/*.md ~/wave4-llama/src/*.txt 2>&1 | head; head -20 ~/wave4-llama/src/CMakeLists.txt 2>&1"),
 ("version","~/wave4-llama/build/bin/llama-cli --version 2>&1 | head; ~/wave4-llama/build/bin/llama-bench --help 2>&1 | grep -i -E 'device|list' | head -20"),
 ("vulkan_devs","vulkaninfo --summary 2>/dev/null | grep -A2 -E '^GPU[0-9]' ; vulkaninfo 2>/dev/null | grep -E 'deviceName|GPU[0-9]:' "),
 ("glslc","which glslc glslangValidator cmake ninja; cmake --version | head -1; ls /usr/include/vulkan/vulkan.h 2>&1; dpkg -l | grep -i -E 'vulkan|shaderc|glsl' | head -20"),
 ("cli_help","~/wave4-llama/build/bin/llama-cli --help 2>&1 | grep -i -E 'conversation|no-cnv|single-turn|prompt|file' | head -20"),
]:
    rc,out=run(cmd)
    print(f"=== {label} rc={rc} ===\n{out[:3500]}", flush=True)
print("RECON2 DONE", flush=True)
_stop=True
