#!/usr/bin/env python3
import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
run("grep -rn 'vec_dot_q8_0_q8_1\\|mul_mat_vec_q8_0\\|vec_dot_q8_0' $HOME/src/llama.cpp/ggml/src/ggml-cuda/*.cuh $HOME/src/llama.cpp/ggml/src/ggml-cuda/*.cu 2>/dev/null | head -50; echo ===MMVQ===; ls $HOME/src/llama.cpp/ggml/src/ggml-cuda/mmv* $HOME/src/llama.cpp/ggml/src/ggml-cuda/*vec* 2>/dev/null; grep -rln 'Q8_0' $HOME/src/llama.cpp/ggml/src/ggml-cuda/ | head -20")
print("[done]", flush=True)
