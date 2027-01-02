#!/usr/bin/env python3
"""Build token-exact corpus slices for the C3 sliced-perplexity mode:
tokenize the pinned corpus with the baseline GGUF's own tokenizer
(llama-tokenize), split ids into 4x512 windows, detokenize each
window to a slice file, and verify each slice's token count.
Also dumps llama-perplexity --help to check for an offset option.
"""
import json, os, re, subprocess
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
CORPUS = "/mnt/nvme-stage/auth-work/eval_corpus.txt"
OUT = "/mnt/nvme-stage/auth-work/phase2/slices"
os.makedirs(OUT, exist_ok=True)
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

def sh(cmd, timeout=600):
    p = subprocess.run(cmd, shell=True, env=env, capture_output=True,
                       text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr

rc, so, se = sh(f"{LLAMA}/llama-perplexity --help 2>&1 | "
                "grep -iE 'offset|start|chunk' | head")
print("perplexity offset-ish options:", so.strip() or "(none)")

text = open(CORPUS, encoding="utf-8").read()
with open("/tmp/corpus_in.txt", "w", encoding="utf-8") as f:
    f.write(text)
rc, so, se = sh(f"{LLAMA}/llama-tokenize -m {MODEL} -f /tmp/corpus_in.txt "
                "--ids --no-bos 2>/dev/null | tail -1")
ids = [int(x) for x in re.findall(r"\d+", so)]
print(f"corpus tokens (no-bos): {len(ids)}")
counts = []
for i in range(4):
    part = ids[i * 512:(i + 1) * 512]
    arg = " ".join(str(x) for x in part)
    with open("/tmp/ids_in.txt", "w") as f:
        f.write(arg)
    rc, so, se = sh(f"{LLAMA}/llama-tokenize -m {MODEL} -f /tmp/ids_in.txt "
                    "--detokenize 2>/dev/null")
    slice_text = so
    path = f"{OUT}/slice{i+1}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(slice_text)
    rc2, so2, se2 = sh(f"{LLAMA}/llama-tokenize -m {MODEL} -f {path} "
                       "--ids --no-bos 2>/dev/null | tail -1")
    n2 = len(re.findall(r"\d+", so2))
    counts.append(n2)
    print(f"slice{i+1}: {len(part)} ids -> text {len(slice_text)} chars "
          f"-> retokenized {n2}")
print(json.dumps({"corpus_tokens": len(ids), "slice_tokens": counts}))
print("=== done ===")
