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
rc, out = run(f"grep -n 'cannot run the operation' {BE}")
print("ASSERT_SITE: " + out.replace("\n"," | "), flush=True)
rc, out = run(f"sed -n '1370,1425p' {BE}")
print("BACKEND_REGION:\n" + out[:2400], flush=True)
rc, out = run(f"sed -n '4202,4245p' {CU}")
print("SUPPORTS_HEAD:\n" + out[:2000], flush=True)
print("DONE_FETCH5", flush=True)
