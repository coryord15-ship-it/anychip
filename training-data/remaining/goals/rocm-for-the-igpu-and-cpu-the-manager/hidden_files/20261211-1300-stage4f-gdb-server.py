import subprocess, os
def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    if extra_env: env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
CU = "~/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"
rc, out = run(f"sed -n '4743,4762p' {CU}")
print("SUPPORTS_BUFT_BODY:\n" + out[:1100], flush=True)
rc, out = run(f"grep -n 'GGML_OP_NONE' {CU} | head -5")
print("NONE_SITES: " + out.replace("\n"," | "), flush=True)
rc, out = run(f"sed -n '4358,4420p' {CU}")
print("SUPPORTS_END:\n" + out[:2400], flush=True)
run("pkill -f 'llama-server'; pkill -f 'llama-cli'; sleep 3; true", 40)
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SRV = "~/src/llama.cpp/build-hip-mgr/bin/llama-server"
env = {"HIP_VISIBLE_DEVICES": "0,2", "GGML_MGR_IGPU": "1", "LD_LIBRARY_PATH": "~/rocblas-combo-install/lib"}
gdbcmd = (f"gdb --batch -ex 'set debuginfod enabled off' -ex run -ex 'bt 18' "
          f"--args {SRV} -m {MODEL} -ngl 99 --fit off "
          f"-ot 'blk\\.([0-9])\\.ffn_.*_exps=ROCm1' "
          f"-ot 'blk\\.([1-3][0-9])\\.ffn_.*_exps=CPU' "
          f"-c 4096 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --port 8080 2>&1 | grep -av TensileLibrary | tail -34")
rc, out = run(gdbcmd, 900, env)
print("GDB_OUT:\n" + out[:3400], flush=True)
run("pkill -9 -f 'llama-server'; true", 30)
print("DONE_STAGE4F", flush=True)
