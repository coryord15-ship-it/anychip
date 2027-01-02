#!/usr/bin/env python3
"""Discovery 9070XT - job 2a: full tensor inventory to file + print the
ggml dequantizer sources from the box's own llama.cpp checkout, so the
extraction job transcribes the algorithms from source, not memory."""
import os, struct, subprocess, time
from collections import Counter

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli"):
    run(f"pkill -f '{pat}'")

BASE = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/"
SHARDS = [BASE + "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
          BASE + "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"]
GGML_TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",4:"Q4_2",5:"Q4_3",6:"Q5_0",7:"Q5_1",
              8:"Q8_0",9:"Q8_1",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",
              15:"Q8_K",16:"I8",17:"I16",18:"I32",19:"BF16"}
KV_FIXED = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def parse(path):
    with open(path, "rb") as f:
        data = f.read(1 << 26)
    assert data[:4] == b"GGUF"
    n_tensors, n_kv = struct.unpack_from("<QQ", data, 8)
    off = 24
    def rd_str(o):
        n, = struct.unpack_from("<Q", data, o); o += 8
        return data[o:o+n].decode("utf-8", "replace"), o + n
    meta = {}
    for _ in range(n_kv):
        key, off = rd_str(off)
        t, = struct.unpack_from("<I", data, off); off += 4
        if t == 8:
            v, off = rd_str(off); meta[key] = v
        elif t == 9:
            et, cnt = struct.unpack_from("<IQ", data, off); off += 12
            if et == 8:
                for _ in range(cnt):
                    _, off = rd_str(off)
            else:
                off += {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et] * cnt
        else:
            off += KV_FIXED[t]
    tensors = []
    for _ in range(n_tensors):
        name, off = rd_str(off)
        nd, = struct.unpack_from("<I", data, off); off += 4
        dims = struct.unpack_from("<" + "Q"*nd, data, off); off += 8*nd
        t, o64 = struct.unpack_from("<IQ", data, off); off += 12
        tensors.append({"name": name, "type": GGML_TYPES.get(t, f"type{t}"),
                        "dims": list(dims), "offset": o64})
    return meta, tensors, off

os.makedirs("~/discovery-9070xt", exist_ok=True)
import json
all_inv = {}
for si, path in enumerate(SHARDS, 1):
    meta, tensors, hdr_end = parse(path)
    all_inv[f"shard{si}"] = {"file": os.path.basename(path), "header_end": hdr_end,
                             "alignment": meta.get("general.alignment", 32),
                             "tensors": tensors}
    hb(f"shard{si}: {len(tensors)} tensors, header_end={hdr_end}, "
       f"alignment={meta.get('general.alignment', 32)}, types={dict(Counter(t['type'] for t in tensors))}")
with open("~/discovery-9070xt/inventory.json", "w") as f:
    json.dump(all_inv, f)
hb("inventory.json written")

# chosen-tensor types, printed explicitly
WANT = ["token_embd.weight", "output.weight",
        "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight",
        "blk.20.ffn_gate_exps.weight", "blk.20.ffn_down_exps.weight",
        "blk.40.ffn_gate_exps.weight", "blk.40.ffn_down_exps.weight",
        "blk.3.attn_q.weight", "blk.3.attn_output.weight",
        "blk.39.attn_q.weight", "blk.39.attn_output.weight",
        "blk.20.attn_qkv_gate.weight", "blk.40.attn_q.weight"]
lookup = {}
for s in all_inv.values():
    for t in s["tensors"]:
        lookup[t["name"]] = (t["type"], t["dims"])
for w in WANT:
    hb(f"WANT {w}: {lookup.get(w, 'NOT FOUND')}")

# --- print dequantizer sources from the box's ggml-quants.c ---
src = None
for cand in ("~/src/llama.cpp/ggml/src/ggml-quants.c",
             "~/src/llama.cpp/ggml/src/ggml-quants.cpp"):
    if os.path.exists(cand):
        src = cand; break
hb(f"ggml-quants source: {src}")
if src:
    text = open(src).read()
    for fn in ("get_scale_min_k4", "dequantize_row_q4_K", "dequantize_row_q5_K",
               "dequantize_row_q6_K", "dequantize_row_q8_0"):
        i = text.find("void " + fn)
        if i < 0:
            i = text.find(fn + "(")
        if i < 0:
            hb(f"FUNC {fn}: NOT FOUND"); continue
        # print from the definition start to the closing brace at col 0
        j = text.find("\n}\n", i)
        hb(f"===== {fn} =====\n" + text[max(0, i-200): j+3][:4200])
hb("JOB2A DONE")
