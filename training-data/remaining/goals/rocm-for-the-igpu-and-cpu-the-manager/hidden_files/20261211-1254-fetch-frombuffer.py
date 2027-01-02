import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
BE = "~/src/llama.cpp/ggml/src/ggml-backend.cpp"
CU = "~/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"
LOG = "~/joe-link/gap-probe/stage4d-server.log"
rc, out = run(f"grep -n 'backend_from_buffer' {BE} | head -4")
print("FROMBUF_SITES: " + out.replace("\n"," | "), flush=True)
rc, ln = run(f"grep -n 'static int ggml_backend_sched_backend_from_buffer' {BE} | head -1 | cut -d: -f1")
try:
    n = int(ln)
    rc, out = run(f"sed -n '{n},{n+38}p' {BE}")
    print("FROMBUF_BODY:\n" + out[:2100], flush=True)
except Exception as e:
    print("FROMBUF_ERR", e, ln, flush=True)
rc, out = run(f"sed -n '4296,4360p' {CU}")
print("SUPPORTS_TAIL:\n" + out[:2600], flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | grep -aiE 'ROCm1|device list|ggml_cuda_init|available devices' | head -10")
print("SERVER_DEVICES:\n" + out[:1000], flush=True)
print("DONE_FETCH6", flush=True)
