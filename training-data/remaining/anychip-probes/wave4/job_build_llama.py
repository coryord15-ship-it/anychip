import subprocess, threading, time, os, sys

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30)
        print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

def run(cmd, cwd=None):
    print("+", cmd, flush=True)
    pr = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in pr.stdout:
        print(line, end="", flush=True)
    pr.wait()
    print(f"[exit {pr.returncode}]", flush=True)
    return pr.returncode

os.makedirs(os.path.expanduser("~/wave4-llama"), exist_ok=True)
rc = run("git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/wave4-llama/src")
run("cd ~/wave4-llama/src && git rev-parse HEAD && git log -1 --format=%ci")
run("cmake -S ~/wave4-llama/src -B ~/wave4-llama/build -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release")
rc = run("cmake --build ~/wave4-llama/build -j 8 --target llama-server llama-bench llama-perplexity llama-cli")
run("ls -la ~/wave4-llama/build/bin/ | grep -E 'llama-(server|bench|perplexity|cli)' ; ~/wave4-llama/build/bin/llama-cli --version 2>&1 | head -3")
_stop = True
print("BUILD_LLAMA_DONE rc=", rc, flush=True)
