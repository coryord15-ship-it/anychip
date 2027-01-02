#!/usr/bin/env python3
"""Battery session 2 — freed item #260 via the C2 harness:
does RNE beat truncation at the FP8 activation conversion point,
verdict = end-task score (perplexity). Vehicle: Qwen2.5-3B-Instruct
from the local HF cache. Arms share identical weight treatment
(e4m3fn per-row fake-quant) so the activation-mode delta is
isolated; a no-substitution baseline and a stochastic arm ride
along. Scope: this vehicle, this format/granularity — the item's
named instance (Glimmer) rides the same harness when its HF
checkpoint is staged on this filesystem."""
import json, os, sys, time
_VENV = os.path.expanduser("~/exl3-test/exl3-vllm-rdna4/.venv-vllm/bin/python")
if ".venv-vllm" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch

ZB = os.path.expanduser("~/fp8-2000-run-zb/c2_fakequant")
sys.path.insert(0, ZB)
OUT = os.path.expanduser("~/battery-out")
res = {"boundary": {"device": "RX 9070 XT gfx1201 (asserted by name)",
                    "stack": "torch 2.14.0+rocm7.2 (vllm venv; transformers lives there), C2 fq.py",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

dev = None
for i in range(torch.cuda.device_count()):
    nm = torch.cuda.get_device_name(i)
    beat(f"cuda:{i} = {nm}")
    if "9070" in nm:
        dev = f"cuda:{i}"
assert dev, "9070 XT not visible to torch"
res['device'] = f"{dev} {torch.cuda.get_device_name(int(dev[-1]))}"
torch.cuda.set_device(dev)

import fq
from transformers import AutoModelForCausalLM, AutoTokenizer

import glob
MODEL = None
for repo in ("models--Qwen--Qwen2.5-3B-Instruct",
             "models--Qwen--Qwen3-4B-Instruct-2507"):
    for snap in sorted(glob.glob(os.path.expanduser(
            f"~/.cache/huggingface/hub/{repo}/snapshots/*"))):
        files = set(os.listdir(snap))
        beat(f"snapshot {repo}: {sorted(files)}")
        if ("config.json" in files and "tokenizer.json" in files
                and any(f.endswith(".safetensors") for f in files)):
            MODEL = snap
            break
    if MODEL:
        break
assert MODEL, "no complete HF snapshot in the local cache"
res['model_snapshot'] = MODEL
beat(f"loading {MODEL}")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16).to(dev).eval()

TEXTS = [
    "The history of the steam engine stretches back further than most people "
    "realize. Long before the industrial revolution, inventors in Alexandria "
    "were building small turbines that spun when heated, though nobody at the "
    "time thought to put them to practical work. It was only in the eighteenth "
    "century, when mines in Britain began flooding faster than horses could "
    "pump them dry, that steam power found its first real job.",
    "Cooking rice properly is mostly a matter of water and patience. Rinse the "
    "grains until the water runs almost clear, then let them soak for twenty "
    "minutes before the pot ever sees heat. The ratio that works for most "
    "long-grain varieties is one part rice to one and a half parts water, "
    "brought to a boil, covered, and left on the lowest possible flame.",
    "A small business lives or dies on its cash flow, and cash flow is a "
    "timing problem more than a profit problem. A shop can sell more every "
    "month and still fail, if its customers pay in sixty days while its "
    "suppliers demand payment in fifteen. The owners who survive are the ones "
    "who watch the calendar as carefully as the ledger.",
    "When a forest burns, the story does not end with the fire. Within weeks, "
    "fungi thread through the ash, and seeds that waited decades for exactly "
    "this signal begin to split open. Some pine cones only release their "
    "seeds after exposure to intense heat, which means the next generation of "
    "the forest is quite literally born from the destruction of the last.",
    "The committee met on Tuesday to discuss the bridge repairs. Engineers "
    "estimated the work would take fourteen months and require closing two of "
    "the four lanes, a prospect that drew complaints from every business on "
    "the east side of the river. The mayor asked for a revised plan that kept "
    "at least three lanes open during the morning commute.",
    "Learning a second language as an adult is slower than it is for a child, "
    "but the adult brings advantages a child does not have: discipline, a "
    "larger vocabulary in the first language, and a clear reason for trying. "
    "The students who make the fastest progress are not the most talented but "
    "the most consistent, practicing a little every day rather than in long "
    "weekend bursts.",
]

def ppl(m):
    return fq.perplexity(m, tok, TEXTS, device=dev, max_len=1024, stride=512)

beat("baseline perplexity")
res['ppl_baseline'] = ppl(model)
beat(f"baseline {res['ppl_baseline']:.4f}")

names = [n for n, m in model.named_modules()]
originals = fq.snapshot(model, set(names))

def run_arm(label, act):
    rep = fq.substitute(model, fmt='e4m3fn', granularity='per-row', act=act)
    val = ppl(model)
    res[f'ppl_{label}'] = val
    res[f'n_substituted_{label}'] = len(rep)
    beat(f"{label}: ppl {val:.4f} ({len(rep)} modules)")
    fq.restore(model, [n for n, _ in rep], originals)
    return val

run_arm("weights_only", None)
run_arm("act_rne", fq.ActQuantizer('e4m3fn', mode='rne', granularity='per-token'))
run_arm("act_trunc", fq.ActQuantizer('e4m3fn', mode='trunc', granularity='per-token'))
torch.manual_seed(20270101)
run_arm("act_stochastic", fq.ActQuantizer('e4m3fn', mode='stochastic', granularity='per-token'))

res['delta_rne_vs_trunc'] = res['ppl_act_trunc'] - res['ppl_act_rne']
res['delta_act_rne_vs_weights_only'] = res['ppl_act_rne'] - res['ppl_weights_only']
with open(os.path.join(OUT, 's2_c2_260.json'), 'w') as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1), flush=True)
beat("c2-260 complete")
