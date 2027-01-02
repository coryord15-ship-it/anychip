#!/usr/bin/env python3
"""Battery session 5 — llama.cpp cluster legs on the dual-backend
build + FP8 GGUF:
- rates per backend device (llama-bench): #1621/#1767 rates,
  #1701 part 2 (Vulkan runs the FP8 GGUF: outcome + rate)
- greedy generation identity/divergence per device: #1661/#1767
- hybrid layer-split run (HIP+Vulkan in one process): #1108
  (the phase-split form is not expressible in llama.cpp; recorded)
- perplexity per device at two context lengths: #1345/#1374
  (whole-model NLL divergence, labelled proxy)
Writes s5_llama_legs.json incrementally."""
import json, os, re, subprocess, time
OUT = os.path.expanduser("~/battery-out")
S5 = os.path.join(OUT, "s5")
SRC = os.path.expanduser("~/wave4-llama/src")
BIN = os.path.join(SRC, "build-s5", "bin")
GGUF = os.path.join(S5, "fp8_test.gguf")
RESF = os.path.join(OUT, "s5_llama_legs.json")
res = {"boundary": {"vehicle": "build-s5 llama-cli/bench/perplexity, fp8_test.gguf (F8_E4M3 weights)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def save():
    with open(RESF, 'w') as f: json.dump(res, f, indent=1)
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True); save()
def run(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

rc, out = run(f"{BIN}/llama-cli --list-devices 2>&1 | head -12")
names = []
for line in out.splitlines():
    m = re.match(r'\s*((?:ROCm|HIP|Vulkan)\d+):', line)
    if m and '9070' in line and m.group(1) not in names:
        names.append(m.group(1))
res['devices'] = names
res['devices_raw'] = out[-400:]
beat(f"devices: {names}")

rc, out = run(f"{BIN}/llama-bench --help 2>&1 | head -40")
res['bench_help'] = out[-1200:]

# ---- rates per device (llama-bench) ----
res['bench'] = {}
for d in names:
    rc, out = run(f"{BIN}/llama-bench -m {GGUF} -ngl 99 -p 512 -n 128 -r 2 "
                  f"--device {d} 2>&1 | tail -8", timeout=600)
    res['bench'][d] = {'rc': rc, 'out': out[-900:]}
    beat(f"bench {d}: rc={rc}")

# ---- greedy generation per device ----
PROMPT = "The capital of France is"
res['gen'] = {}
for d in names:
    rc, out = run(f"{BIN}/llama-cli -m {GGUF} -p '{PROMPT}' -n 64 --temp 0 "
                  f"-ngl 99 --device {d} --no-warmup --fit off --simple-io 2>/dev/null | tail -4",
                  timeout=420)
    res['gen'][d] = {'rc': rc, 'out': out[-700:]}
    beat(f"gen {d}: rc={rc}")
if len(names) == 2:
    a = res['gen'][names[0]]['out']; b = res['gen'][names[1]]['out']
    res['gen_divergence'] = {'identical_text': a == b,
                             'note': 'completion text compared as emitted (tail window)'}

# ---- hybrid layer split (#1108 nearest expressible form) ----
if len(names) == 2:
    both = ",".join(names)
    rc, out = run(f"{BIN}/llama-cli -m {GGUF} -p '{PROMPT}' -n 32 --temp 0 "
                  f"-ngl 99 --device {both} --tensor-split 1,1 --split-mode layer "
                  f"--no-warmup --fit off --simple-io 2>&1 | tail -8", timeout=420)
    res['hybrid_layer_split'] = {'rc': rc, 'out': out[-900:]}
    beat(f"hybrid: rc={rc}")
res['hybrid_phase_split'] = {
    'wall': "llama.cpp has no phase split (prefill on one backend, "
            "decode on another) in this tree: --split-mode splits by "
            "layer/row across devices within every phase. The phase "
            "form of #1108 is not expressible; the layer-split run "
            "above is the nearest leg."}

# ---- perplexity per device x context (#1345/#1374 proxy) ----
text_src = os.path.join(SRC, "ggml", "src", "ggml-vulkan", "README.md")
if not os.path.exists(text_src):
    text_src = os.path.join(SRC, "README.md")
with open(text_src, errors='replace') as f:
    text = f.read()
txt = os.path.join(S5, "ppl_text.txt")
with open(txt, 'w') as f:
    f.write(text * 4)
res['ppl'] = {}
for d in names:
    for ctx in (512, 2048):
        rc, out = run(f"{BIN}/llama-perplexity -m {GGUF} -f {txt} -c {ctx} "
                      f"--chunks 6 -ngl 99 --device {d} 2>&1 | tail -6",
                      timeout=900)
        m = re.findall(r"Final estimate: PPL = ([0-9.]+)", out)
        res['ppl'][f"{d}_c{ctx}"] = {'rc': rc, 'ppl': float(m[-1]) if m else None,
                                     'out': out[-500:]}
        beat(f"ppl {d} c{ctx}: rc={rc} ppl={res['ppl'][f'{d}_c{ctx}']['ppl']}")
save()
beat("llama legs complete")
