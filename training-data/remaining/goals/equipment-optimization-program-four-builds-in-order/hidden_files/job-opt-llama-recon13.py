#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("grep -n 'ggml_cuda_mul_mat_vec_q\\|ggml_cuda_mul_mat_vec_f\\|static void mul_mat_vec\\|use_mul_mat_vec' $HOME/src/llama.cpp/ggml/src/ggml-cuda/mmvq.cu $HOME/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu | head -40; echo ===; grep -n 'mul_mat_vec_q' $HOME/src/llama.cpp/ggml/src/ggml-cuda/mmvq.cuh")
print("[done]", flush=True)
