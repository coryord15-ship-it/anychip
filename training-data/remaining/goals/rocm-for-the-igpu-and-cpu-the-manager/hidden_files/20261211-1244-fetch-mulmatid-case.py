import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
SRC = "~/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"
rc, out = run(f"awk 'NR>=4202 && NR<=4360 && /MUL_MAT_ID|case GGML_OP_MUL_MAT/ {{print NR\": \"$0}}' {SRC}")
print("CASE_LINES: " + out.replace("\n"," | ")[:600], flush=True)
rc, nums = run(f"grep -n 'case GGML_OP_MUL_MAT' {SRC} | head -4")
print("GREPLINES: " + nums.replace("\n"," | "), flush=True)
# print the exact block starting at the supports_op MUL_MAT case (the one after line 4202)
rc, out = run(f"awk 'NR>=4250 && NR<=4305' {SRC}")
print("BLOCK:\n" + out, flush=True)
print("DONE_FETCH3", flush=True)
