import subprocess, os
def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    if extra_env: env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
WORK = "~/joe-link/gap-probe"
run("pkill -f 'llama-server'; sleep 3; true", 40)
GDBSCRIPT = os.path.join(WORK, "probe3.gdb")
with open(GDBSCRIPT, "w") as f:
    f.write("""set debuginfod enabled off
set pagination off
break ggml_abort
run
frame 1
info args
printf "TENSOR op=%d name=%s view_src=%p buffer=%p\\n", tensor->op, tensor->name, tensor->view_src, tensor->buffer
printf "N_BACKENDS=%d\\n", sched->n_backends
print (char*)ggml_backend_dev_name(ggml_backend_get_device(sched->backends[0]))
print (char*)ggml_backend_dev_name(ggml_backend_get_device(sched->backends[1]))
print (char*)ggml_backend_dev_name(ggml_backend_get_device(sched->backends[2]))
print ggml_backend_supports_buft(sched->backends[0], tensor->buffer->buft)
print ggml_backend_supports_buft(sched->backends[1], tensor->buffer->buft)
print ggml_backend_supports_buft(sched->backends[2], tensor->buffer->buft)
print ggml_backend_supports_op(sched->backends[0], tensor)
print ggml_backend_supports_op(sched->backends[1], tensor)
print ggml_backend_supports_op(sched->backends[2], tensor)
bt 8
kill
quit
""")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SRV = "~/src/llama.cpp/build-hip-mgr/bin/llama-server"
env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
env["HIP_VISIBLE_DEVICES"] = "0,2"; env["GGML_MGR_IGPU"] = "1"
env["LD_LIBRARY_PATH"] = "~/rocblas-combo-install/lib"
argv = ["gdb", "--batch", "-x", GDBSCRIPT, "--args", SRV, "-m", MODEL, "-ngl", "99", "--fit", "off",
        "-ot", r"blk\.([0-9])\.ffn_.*_exps=ROCm1",
        "-ot", r"blk\.([1-3][0-9])\.ffn_.*_exps=CPU",
        "-c", "4096", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on", "--port", "8080"]
try:
    p = subprocess.run(argv, capture_output=True, text=True, timeout=900, env=env)
    out = p.stdout + p.stderr
except subprocess.TimeoutExpired as e:
    out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + "\nGDB_TIMEOUT"
lines = [l for l in out.split("\n") if "TensileLibrary" not in l]
print("GDB_PROBE3_OUT:\n" + "\n".join(lines[-34:])[:3400], flush=True)
run("pkill -9 -f 'llama-server'; true", 30)
print("DONE_STAGE4G3", flush=True)
