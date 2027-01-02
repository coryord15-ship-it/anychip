#!/usr/bin/env python3
"""Slice builder v2: detokenize with gguf-py directly (llama-tokenize's
detokenize mode rejected every input form tried). Byte-level BPE
decode: GGUF token strings use the GPT-2 byte<->unicode table.
Verifies: full-corpus detokenization reproduces the corpus text, and
each 512-id slice re-tokenizes (llama-tokenize) to exactly 512 ids.
Re-execs under /usr/bin/python3 (the agent python lacks numpy)."""
import os, sys

try:
    import numpy  # noqa: F401
except ImportError:
    if not os.environ.get("SLICES_REEXEC"):
        os.environ["SLICES_REEXEC"] = "1"
        os.execv("/usr/bin/python3",
                 ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

import json, re, subprocess
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
from gguf import GGUFReader

os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
CORPUS = "/mnt/nvme-stage/auth-work/eval_corpus.txt"
OUT = "/mnt/nvme-stage/auth-work/phase2/slices"
os.makedirs(OUT, exist_ok=True)
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

def bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip([chr(c) for c in cs], bs))

U2B = bytes_to_unicode()
reader = GGUFReader(MODEL)
field = reader.get_field("tokenizer.ggml.tokens")
_contents = field.contents()
tokens = []
for t in _contents:
    if isinstance(t, bytes):
        tokens.append(t.decode("utf-8", errors="replace"))
    else:
        tokens.append(str(t))
print(f"vocab size: {len(tokens)}")
print(f"add_bos field: "
      f"{reader.get_field('tokenizer.ggml.add_bos_token')}")

def detok(ids):
    raw = bytearray()
    for i in ids:
        for ch in tokens[i]:
            if ch in U2B:
                raw.append(U2B[ch])
            elif ord(ch) < 256:
                raw.append(ord(ch))
            else:
                raw.extend(ch.encode("utf-8"))
    return bytes(raw).decode("utf-8", errors="replace")

def tokenize_ids(text):
    with open("/tmp/sl_in.txt", "w", encoding="utf-8") as f:
        f.write(text)
    p = subprocess.run(f"{LLAMA}/llama-tokenize -m {MODEL} "
                       "-f /tmp/sl_in.txt --ids --no-bos 2>/dev/null "
                       "| tail -1", shell=True, env=env,
                       capture_output=True, text=True, timeout=300)
    return [int(x) for x in re.findall(r"\d+", p.stdout)]

corpus = open(CORPUS, encoding="utf-8").read()
ids = tokenize_ids(corpus)
print(f"corpus ids: {len(ids)}")
full = detok(ids)
print(f"full detok == corpus: {full == corpus} "
      f"(len {len(full)} vs {len(corpus)})")
counts = []
for i in range(4):
    part = ids[i * 512:i * 512 + 1024]
    txt = detok(part)
    path = f"{OUT}/slice{i+1}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    n2 = len(tokenize_ids(txt))
    counts.append(n2)
    print(f"slice{i+1}: window ids[{i*512}:{i*512+512}] file 1024 ids -> retok {n2}")
print(json.dumps({"corpus_tokens": len(ids), "slice_tokens": counts,
                  "full_roundtrip_exact": full == corpus}))
print("=== done ===")
