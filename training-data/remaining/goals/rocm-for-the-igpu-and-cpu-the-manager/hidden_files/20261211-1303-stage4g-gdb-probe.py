import subprocess, os
def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    if extra_env: env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
run("pkill -f 'llama-server'; sleep 3; true", 40)
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SRV = "~/src/llama.cpp/build-hip-mgr/bin/llama-server"
env = {"HIP_VISIBLE_DEVICES": "0,2", "GGML_MGR_IGPU": "1", "LD_LIBRARY_PATH": "~/rocblas-combo-install/lib"}
ex = [
    "-ex", "set debuginfod enabled off",
    "-ex", "break ggml-backend.cpp:1405",
    "-ex", "run",
    "-ex", "printf \"TENSOR op=%d name=%s view_src=%p buffer=%p\\n\", tensor->op, tensor->name, tensor->view_src, tensor->buffer",
    "-ex", "printf \"N_BACKENDS=%d\\n\", sched->n_backends",
    "-ex", "print (char*)ggml_backend_dev_name(ggml_backend_get_device(sched->backends[0]))",
    "-ex", "print (char*)ggml_backend_dev_name(ggml_backend_get_device(sched->backends[1]))",
    "-ex", "print (char*)ggml_backend_dev_name(ggml_backend_get_device(sched->backends[2]))",
    "-ex", "print ggml_backend_supports_buft(sched->backends[0], tensor->buffer->buft)",
    "-ex", "print ggml_backend_supports_buft(sched->backends[1], tensor->buffer->buft)",
    "-ex", "print ggml_backend_supports_buft(sched->backends[2], tensor->buffer->buft)",
    "-ex", "print ggml_backend_supports_op(sched->backends[0], tensor)",
    "-ex", "print ggml_backend_supports_op(sched->backends[1], tensor)",
    "-ex", "print ggml_backend_supports_op(sched->backends[2], tensor)",
    "-ex", "bt 6",
]
gdbcmd = "gdb --batch " + " ".join(f"'{e}'" if e.startswith(("print", "break", "set", "run", "bt")) else e for e in ex)
# rebuild cleanly: pass each -ex pair explicitly
args = []
for e in ex:
    args.append(e)
cmd = "gdb --batch " + " ".join(args) + f" --args {SRV} -m {MODEL} -ngl 99 --fit off -ot 'blk\\.([0-9])\\.ffn_.*_exps=ROCm1' -ot 'blk\\.([1-3][0-9])\\.ffn_.*_exps=CPU' -c 4096 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --port 8080 2>&1 | grep -av TensileLibrary | tail -30"
rc, out = run(cmd, 900, env)
print("GDB_PROBE_OUT:\n" + out[:3200], flush=True)
run("pkill -9 -f 'llama-server'; true", 30)
print("DONE_STAGE4G", flush=True)
