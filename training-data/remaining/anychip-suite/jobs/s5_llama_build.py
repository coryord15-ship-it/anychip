#!/usr/bin/env python3
"""Battery session 5 — llama.cpp vehicle build: ONE static binary
with BOTH backends (GGML_HIP + GGML_VULKAN) from the house tree,
plus the synthetic FP8 (type 43 f8_e4m3) GGUF, plus smoke runs on
each backend device. Writes s5_llama_build.json incrementally."""
import json, os, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
OUT = os.path.expanduser("~/battery-out")
S5 = os.path.join(OUT, "s5")
os.makedirs(S5, exist_ok=True)
SRC = os.path.expanduser("~/wave4-llama/src")
BUILD = os.path.join(SRC, "build-s5")
RESF = os.path.join(OUT, "s5_llama_build.json")
res = {"boundary": {"tree": SRC, "build": BUILD,
                    "config": "GGML_HIP=ON GGML_VULKAN=ON shared (GGML_STATIC refused with HIP by this tree)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def save():
    with open(RESF, 'w') as f: json.dump(res, f, indent=1)
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True); save()
def run(cmd, timeout=1500, cwd=None):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

beat("build start")
rc, out = run(f"ls {SRC}/models/ggml-vocab-llama-bpe.gguf; "
              f"grep -n 'GGML_TYPE_F8_E4M3' {SRC}/ggml/include/ggml.h | head -2; "
              f"ls {SRC}/gguf-py/gguf | head -5")
res['recon'] = out[-600:]
beat(f"recon: {out.strip()[-200:]}")

if not os.path.exists(os.path.join(BUILD, "bin", "llama-cli")):
    # NOTE: GGML_STATIC is refused with HIP by this tree
    # ("Static linking not supported for HIP/ROCm", ggml-hip
    # CMakeLists) -- shared build it is; one binary loads both
    # backend modules, which is also what the #1108 hybrid needs.
    # Fresh dir every attempt: a failed configure poisons the
    # cache (run 1's GGML_STATIC=ON survived into run 2).
    run(f"rm -rf {BUILD}")
    rc, out = run(f"cmake -S {SRC} -B {BUILD} -DGGML_HIP=ON -DGGML_VULKAN=ON "
                  f"-DLLAMA_CURL=OFF "
                  f"-DCMAKE_BUILD_TYPE=Release > {S5}/cmake.log 2>&1; echo rc=$?; tail -6 {S5}/cmake.log",
                  timeout=600)
    res['cmake'] = out[-500:]
    beat(f"cmake: {out.strip()[-200:]}")
    rc, out = run(f"cmake --build {BUILD} -j 8 --target llama-cli llama-bench llama-perplexity "
                  f"> {S5}/build.log 2>&1; echo rc=$?; tail -4 {S5}/build.log",
                  timeout=1500)
    res['build'] = out[-500:]
    beat(f"build: {out.strip()[-200:]}")
else:
    beat("binary already present, skipping build")

BIN = os.path.join(BUILD, "bin")
rc, out = run(f"{BIN}/llama-cli --list-devices 2>&1 | head -12")
res['devices'] = out[-500:]
beat(f"devices: {out.strip()[-200:]}")

# ---- synthetic FP8 GGUF ----
GGUF_PATH = os.path.join(S5, "fp8_test.gguf")
if True:  # always regenerate: cheap, and a bad-tokenizer file must not stick
    sys.path.insert(0, os.path.join(SRC, "gguf-py"))
    import numpy as np
    import torch
    import gguf
    vocab_file = os.path.join(SRC, "models", "ggml-vocab-llama-bpe.gguf")
    reader = gguf.GGUFReader(vocab_file)
    def field(name):
        return reader.fields[name].contents()
    tokens = field('tokenizer.ggml.tokens')
    types = field('tokenizer.ggml.token_type')
    merges = field('tokenizer.ggml.merges')
    pre = field('tokenizer.ggml.pre')
    bos = field('tokenizer.ggml.bos_token_id')
    eos = field('tokenizer.ggml.eos_token_id')
    vocab = len(tokens)
    beat(f"vocab {vocab}")
    rng = np.random.default_rng(20270101)
    def q8(n_out, n_in, scale=0.05):
        x = (rng.standard_normal((n_out, n_in)) * scale).astype(np.float32)
        t = torch.from_numpy(x).to(torch.float8_e4m3fn)
        return t.view(torch.uint8).numpy().copy()
    def f32(*shape, scale=1.0):
        return (rng.standard_normal(shape) * scale).astype(np.float32)
    NL, HID, FF, NH, NKV = 2, 512, 1536, 8, 2
    w = gguf.GGUFWriter(GGUF_PATH, "llama")
    w.add_name("s5-fp8-tiny")
    w.add_context_length(4096)
    w.add_embedding_length(HID)
    w.add_block_count(NL)
    w.add_feed_forward_length(FF)
    w.add_head_count(NH)
    w.add_head_count_kv(NKV)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(HID // NH)
    # llama.cpp's vocab-type map names this BPE family "gpt2";
    # "llama-bpe" is the pre-tokenizer name (tokenizer.ggml.pre),
    # not the model value -- run 1's GGUF died on exactly this.
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pre)
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(bos)
    w.add_eos_token_id(eos)
    F8 = gguf.GGMLQuantizationType.F8_E4M3
    def add8(name, arr):
        # The house loader REQUIRES a companion weight scale for
        # F8_E4M3 tensors (llama-model-loader.cpp: scalar, or one
        # value per output channel). Codes here are pre-scaled, so
        # the companion scale is exactly 1.0.
        w.add_tensor(name, arr, raw_dtype=F8)
        w.add_tensor(name[:-len(".weight")] + ".scale",
                     np.array([1.0], dtype=np.float32))
    # token_embd stays F16: the loader's second scale check
    # rejects a scale companion for the embedding tensor ("not
    # used by this architecture") -- embeddings don't take the
    # MUL_MAT weight-scale slot. All MUL_MAT weights are F8.
    embd16 = (rng.standard_normal((vocab, HID)) * 0.05).astype(np.float16)
    w.add_tensor("token_embd.weight", embd16)
    for i in range(NL):
        p = f"blk.{i}"
        w.add_tensor(f"{p}.attn_norm.weight", f32(HID))
        add8(f"{p}.attn_q.weight", q8(NH * 64, HID))
        add8(f"{p}.attn_k.weight", q8(NKV * 64, HID))
        add8(f"{p}.attn_v.weight", q8(NKV * 64, HID))
        add8(f"{p}.attn_output.weight", q8(HID, NH * 64))
        w.add_tensor(f"{p}.ffn_norm.weight", f32(HID))
        add8(f"{p}.ffn_gate.weight", q8(FF, HID))
        add8(f"{p}.ffn_up.weight", q8(FF, HID))
        add8(f"{p}.ffn_down.weight", q8(HID, FF))
    w.add_tensor("output_norm.weight", f32(HID))
    add8("output.weight", q8(vocab, HID))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    res['gguf'] = {'path': GGUF_PATH, 'bytes': os.path.getsize(GGUF_PATH),
                   'vocab': vocab}
    beat(f"gguf written {res['gguf']['bytes']} B")
else:
    res['gguf'] = {'path': GGUF_PATH, 'bytes': os.path.getsize(GGUF_PATH), 'preexisting': True}
    beat("gguf preexisting")

# ---- smoke: one generation per backend device ----
import re as _re
devs = res.get('devices', '')
names = _re.findall(r'\b((?:ROCm|HIP|Vulkan)\d+):', devs)
names = list(dict.fromkeys(names))
res['device_names'] = names
for d in names:
    rc, out = run(f"{BIN}/llama-cli -m {GGUF_PATH} -p 'The capital of France is' "
                  f"-n 16 --temp 0 -ngl 99 --device {d} --no-warmup --fit off 2>&1 | tail -14",
                  timeout=420)
    res[f'smoke_{d}'] = {'rc': rc, 'out': out[-1100:]}
    beat(f"smoke {d}: rc={rc}")
save()
beat("llama build job complete")
