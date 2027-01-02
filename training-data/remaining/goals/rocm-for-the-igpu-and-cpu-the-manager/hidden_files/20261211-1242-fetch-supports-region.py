import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
SRC = "~/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"
rc, out = run(f"grep -n 'supports_op' {SRC} | head -6")
print("SUPPORTS_SITES: " + out.replace("\n"," | "), flush=True)
rc, out = run(f"awk 'NR>=4245 && NR<=4310' {SRC}")
print("REGION:\n" + out, flush=True)
print("DONE_FETCH2", flush=True)
