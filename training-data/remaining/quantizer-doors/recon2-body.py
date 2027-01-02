import os, json, sys, time, glob

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

inv = json.load(open(r"D:\our-exl3\doors\master-inventory.json"))
# dims for representative tensors of each big class
want = ["blk.0.attn_qkv_gate.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate_shexp.weight", "blk.0.attn_q.weight", "blk.0.attn_output.weight",
        "blk.0.ssm_out.weight", "blk.0.ssm_conv1d.weight", "blk.0.hc_attn_up.weight",
        "blk.0.ffn_gate_inp.weight", "token_embd.weight", "per_layer_token_embd.weight",
        "output.weight", "blk.0.attn_norm.weight"]
for nm in want:
    if nm in inv:
        res("dims", name=nm, dims=inv[nm]["dims"], type=inv[nm]["type"])
    else:
        log(f"MISSING {nm}")
# a full-attention layer and an ssm layer listing
for L in (0, 1, 2, 3):
    names = sorted(n for n in inv if n.startswith(f"blk.{L}."))
    res("layer", layer=L, tensors=names)
# types histogram
from collections import Counter
res("types", hist=dict(Counter(v["type"] for v in inv.values())))
# metadata-ish: any tensor with dims not divisible
bad = [n for n, v in inv.items() if len(v["dims"]) >= 2 and v["dims"][0] % 256 != 0]
res("cols_not_256", count=len(bad), sample=bad[:15])

for root in [r"D:\tools\llamacpp-vulkan-current", r"D:\tools\llama-loyal"]:
    exes = glob.glob(os.path.join(root, "**", "*.exe"), recursive=True)
    res("exes", root=root, found=[os.path.relpath(e, root) for e in exes][:40])
    res("ggufpy", root=root, present=os.path.isdir(os.path.join(root, "gguf-py")))
    res("evalcb", root=root, present=os.path.isdir(os.path.join(root, "examples", "eval-callback")))
    res("src_cml", root=root, present=os.path.exists(os.path.join(root, "CMakeLists.txt")))

print("PROGRESS label=doors-recon2 done=1 total=1 value=done", flush=True)
log("=== QUANTIZER DOORS RECON2 DONE (status=done) ===")
