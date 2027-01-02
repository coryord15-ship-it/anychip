#!/usr/bin/env python3
import json, subprocess, time
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=60)
    print((r.stdout or "")+(r.stderr or ""), flush=True)
# flip plan rollup item1 -> running; llama item0 done, item1 running
for path, edits in [
    ("~/joe-link/opt-plan-phases.json", [(1,"running","Build 1 launched Dec 14: recon complete, design written, integration next.")]),
    ("~/joe-link/opt-llama-phases.json", [(0,"done","Clone ~/src/llama.cpp @ f7c9e791ea16; HIP backend = ggml-cuda sources; Q8_0 MMVQ dispatch in mmvq.cu -> vec_dot_q8_0_q8_1 (dp4a); kernel sources ~/hip-kernel/b5/b8x2_lib_b5.cpp (485 lines, gemv_v4_ldg ~320 GB/s); Q8_0 GGUF at ~/survey/a2/Qwen2.5-3B-Instruct-Q8_0.gguf (3.1G)."),(1,"running","Design written (hidden_files/design-build1.md): hook ggml_cuda_mul_mat_vec_q, RDNA1+Q8_0+ncols==1 gate, env GGML_B8X2_GEMV=0 falls back to stock.")]),
]:
    d=json.load(open(path))
    for idx,state,note in edits:
        d["items"][idx]["state"]=state; d["items"][idx]["note"]=note
    d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(d, open(path,"w"), indent=1)
    print("FLIPPED", path, flush=True)
run("grep -rn '__half2float' $HOME/src/llama.cpp/ggml/src/ggml-cuda/*.cuh $HOME/src/llama.cpp/ggml/src/ggml-cuda/*.cu 2>/dev/null | head -5; grep -rn 'ggml_cuda_h2f\\|GGML_CUDA_CC_IS_RDNA1' $HOME/src/llama.cpp/ggml/src/ggml-cuda/common.cuh | head -10; grep -n 'MATRIX_ROW_PADDING' $HOME/src/llama.cpp/ggml/src/ggml-cuda/common.cuh | head -3")
print("[done]", flush=True)
