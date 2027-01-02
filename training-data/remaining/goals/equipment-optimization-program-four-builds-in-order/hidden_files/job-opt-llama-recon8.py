#!/usr/bin/env python3
import subprocess,sys
part=sys.argv[0]
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
# this job prints mmvq kernel launch section
run("grep -n 'mul_mat_vec_q\\|ggml_cuda_mul_mat_vec_q\\|template.*mmvq\\|launch.*mmvq\\|nrows\\|vec_dot' $HOME/src/llama.cpp/ggml/src/ggml-cuda/mmvq.cu | head -60; echo ===; sed -n '240,290p' $HOME/src/llama.cpp/ggml/src/ggml-cuda/vecdotq.cuh; echo ===877===; sed -n '860,900p' $HOME/src/llama.cpp/ggml/src/ggml-cuda/vecdotq.cuh")
print("[done]", flush=True)
