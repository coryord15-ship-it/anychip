import subprocess, os, time
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
def gpu_used(idx):
    rc, out = run(f"rocm-smi --showmeminfo vram 2>/dev/null | sed -n 's/.*GPU\\[{idx}\\].*Used Memory.*: \\([0-9]*\\).*/\\1/p' | head -1", 30)
    try: return int(out)
    except Exception: return -1
run("pkill -f 'llama-server'; sleep 3; pkill -9 -f 'llama-server'; true", 40)
time.sleep(2)
print(f"BASE gpu0={gpu_used(0)} gpu2={gpu_used(2)}", flush=True)
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SRV = "~/src/llama.cpp/build-hip-mgr/bin/llama-server"
LOG = "~/joe-link/gap-probe/stage4j-server.log"
env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
env["HIP_VISIBLE_DEVICES"] = "0,2"; env["GGML_MGR_IGPU"] = "1"; env["GGML_MGR_DEBUG"] = "1"
env["LD_LIBRARY_PATH"] = "~/rocblas-combo-install/lib"
cmd = (f"{SRV} -m {MODEL} -ngl 99 --fit off --device ROCm0,ROCm1 "
       f"-ot 'blk\\.([0-9])\\.ffn_.*_exps=ROCm1' "
       f"-ot 'blk\\.([1-3][0-9])\\.ffn_.*_exps=CPU' "
       f"-c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080")
with open(LOG, "w") as lf:
    srv = subprocess.Popen(f"setsid nohup {cmd} >> {LOG} 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True, env=env)
    pid = srv.communicate()[0].strip()
print(f"SERVER_LAUNCHED pid={pid}", flush=True)
time.sleep(20)
alive = run(f"kill -0 {pid} 2>/dev/null && echo ALIVE", 15)[1]
print(f"AFTER_20S alive={'ALIVE' in alive} gpu0={gpu_used(0)} gpu2={gpu_used(2)}", flush=True)
print("DONE_STAGE4J_LAUNCH", flush=True)
