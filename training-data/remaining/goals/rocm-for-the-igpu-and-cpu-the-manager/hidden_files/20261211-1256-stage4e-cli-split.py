import subprocess, os, time
def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    if extra_env: env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
WORK = "~/joe-link/gap-probe"
CU = "~/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"
LOG = os.path.join(WORK, "stage4d-server.log")
rc, out = run(f"grep -av TensileLibrary {LOG} | grep -aiE 'buffer size|using device|device [0-9]|total size' | head -14")
print("LOAD_LINES:\n" + out[:1300], flush=True)
rc, ln = run(f"grep -n 'supports_buft' {CU} | head -3")
print("BUFT_SITES: " + ln.replace("\n"," | "), flush=True)
rc, out = run(f"awk 'NR>=4750 && NR<=4810' {CU}")
print("BUFT_REGION:\n" + out[:2200], flush=True)
# llama-cli with the same placement: does core context abort too?
def gpu_used(idx):
    rc, out = run(f"rocm-smi --showmeminfo vram 2>/dev/null | sed -n 's/.*GPU\\[{idx}\\].*Used Memory.*: \\([0-9]*\\).*/\\1/p' | head -1", 30)
    try: return int(out)
    except Exception: return -1
run("pkill -f 'llama-server'; pkill -f 'llama-cli'; sleep 3; true", 40)
print(f"BASE gpu0={gpu_used(0)} gpu2={gpu_used(2)}", flush=True)
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
CLI = "~/src/llama.cpp/build-hip-mgr/bin/llama-cli"
env = {"HIP_VISIBLE_DEVICES": "0,2", "GGML_MGR_IGPU": "1", "LD_LIBRARY_PATH": "~/rocblas-combo-install/lib"}
cmd = (f"{CLI} -m {MODEL} -ngl 99 --fit off "
       f"-ot 'blk\\.([0-9])\\.ffn_.*_exps=ROCm1' "
       f"-ot 'blk\\.([1-3][0-9])\\.ffn_.*_exps=CPU' "
       f"-c 4096 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"-p 'The capital of France is' -n 16 --no-display-prompt 2>&1 | grep -av TensileLibrary | tail -22")
rc, out = run(cmd, 600, env)
print(f"CLI_RC={rc}\nCLI_OUT:\n" + out[:1900], flush=True)
run("pkill -9 -f 'llama-cli'; true", 30)
print(f"END gpu0={gpu_used(0)} gpu2={gpu_used(2)}", flush=True)
print("DONE_STAGE4E", flush=True)
