#!/usr/bin/env python3
import json, time, subprocess
p="~/joe-link/opt-llama-phases.json"
d=json.load(open(p))
d["items"][4]["note"]="Bar 16/16 NOT MET: packed 10/16 vs B5 FP64 anchor (p0 2/8, p1 8/8) — but stock ggml Q8_0 scores the identical 10/16 with byte-identical generated text on both prompts, so the 6-token gap is the ggml-vs-torch-harness environment (GGUF weights + f16 attention/KV), not the kernel. Packed-vs-stock token agreement: 16/16."
d["items"][6]["state"]="done"; d["items"][6]["note"]="record-build1-llama-integration.md written (hidden_files of the program goal): integration works, packed path correct and stock-identical, decode speed parity with stock ggml (81.8 vs 81.9 tg128), 1.76x the B5 harness. FP64-anchor bar missed at 10/16, shared exactly with stock."
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(p,"w"),indent=1)
p2="~/joe-link/opt-plan-phases.json"
d2=json.load(open(p2))
d2["items"][1]["state"]="done"; d2["items"][1]["note"]="Build 1 complete Dec 14: B8-X2 GEMV wired into ggml mmvq (RDNA1+Q8_0 gate, env kill-switch), build-hip-b8x2 clean. llama.cpp runs packed Q8_0 on 5700 XT at 81.8 tok/s decode — parity with stock ggml Q8_0 (81.9), 1.76x the torch harness's 46.41. Correctness: packed output byte-identical to stock on all graded prompts; FP64-anchor agreement 10/16, identical to stock's 10/16 (bar 16/16 not met; gap is environment, not kernel — see record)."
d2["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d2,open(p2,"w"),indent=1)
r=subprocess.run("cd ~/src/llama.cpp && git diff --stat; git status --short ggml/src/ggml-cuda/mmvq.cu", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("[done] close", flush=True)
