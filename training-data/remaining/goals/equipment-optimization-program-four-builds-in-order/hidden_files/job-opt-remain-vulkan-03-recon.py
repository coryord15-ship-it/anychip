import subprocess, os
OUT="~/vulkan-compare"; os.makedirs(OUT, exist_ok=True)
def run(c,t=300,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,env=e); return (r.stdout+r.stderr).strip()
buf=[]
for title,cmd,env in [
 ("git","cd ~/src/llama.cpp && git log --oneline -1 && git rev-parse HEAD",None),
 ("vkbuild","ls -la ~/src/llama.cpp/build-vulkan/bin/ | head -20; grep -E 'GGML_VULKAN|CMAKE_BUILD_TYPE' ~/src/llama.cpp/build-vulkan/CMakeCache.txt | head",None),
 ("vkdevices","~/src/llama.cpp/build-vulkan/bin/llama-bench --list-devices 2>&1 | head -20",None),
 ("vkdevices-pin1","~/src/llama.cpp/build-vulkan/bin/llama-bench --list-devices 2>&1 | head -20",{"GGML_VK_VISIBLE_DEVICES":"1"}),
 ("benchhelp","~/src/llama.cpp/build-vulkan/bin/llama-bench --help 2>&1 | grep -iE 'device|gpu' | head -20",None),
 ("clihelp","~/src/llama.cpp/build-vulkan/bin/llama-cli --help 2>&1 | grep -iE 'device|main-gpu|split' | head -20",None),
 ("hipmgr-devices","~/src/llama.cpp/build-hip-mgr/bin/llama-bench --list-devices 2>&1 | head -12",None),
 ("hip1010-devices","~/src/llama.cpp/build-hip-gfx1010/bin/llama-bench --list-devices 2>&1 | head -12",None),
 ("models-size","ls -la ~/l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf ~/survey/a2/Qwen2.5-3B-Instruct-Q8_0.gguf",None),
 ("l2r-record","grep -riE '2368|342' ~/l2r/*.md 2>/dev/null | head; ls ~/l2r/",None),
]:
    buf.append(f"=== {title} ==="); buf.append(run(cmd,env=env)); print(f"[hb] {title} done",flush=True)
open(OUT+"/recon.txt","w").write("\n".join(buf))
print("\n".join(buf)[:6000])
print("[done] vulkan-recon")
import time; print("HOLD",flush=True); time.sleep(15)
