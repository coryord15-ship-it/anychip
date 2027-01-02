import subprocess, threading, time, os, json
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
HOME=os.path.expanduser("~")
def stream(cmd, t=5400):
    print("CMD:", cmd, flush=True)
    pr=subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0=time.time(); last=time.time()
    try:
        for line in pr.stdout:
            print(line.rstrip()[:300], flush=True)
            last=time.time()
            if time.time()-t0>t:
                pr.kill(); return -99
        pr.wait(); return pr.returncode
    except Exception as e:
        pr.kill(); print("STREAM ERR", e, flush=True); return -98
rc=stream("ls ~/wave4-llama-vk 2>&1 | head -3; du -sh ~/wave4-llama/src")
if not os.path.isdir(os.path.expanduser('~/wave4-llama-vk/src/CMakeLists.txt')):
    rc=stream("mkdir -p ~/wave4-llama-vk && cp -a ~/wave4-llama/src ~/wave4-llama-vk/src && ls ~/wave4-llama-vk/src | head -5", 1200)
    print("COPY rc", rc, flush=True)
rc=stream("cd ~/wave4-llama-vk && cmake -S src -B build -DGGML_VULKAN=ON -DGGML_HIP=OFF -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -20", 900)
print("CONFIGURE rc", rc, flush=True)
rc=stream("cd ~/wave4-llama-vk && cmake --build build --target llama-bench -j 12 2>&1 | tail -30", 5400)
print("BUILD rc", rc, flush=True)
rc=stream("ls -lh ~/wave4-llama-vk/build/bin/ 2>&1; ~/wave4-llama-vk/build/bin/llama-bench --version 2>&1 | head -3")
print("VK_BUILD DONE", flush=True)
_stop=True
