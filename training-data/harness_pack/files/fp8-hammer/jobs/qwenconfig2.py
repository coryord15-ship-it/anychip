import json
p = "/mnt/nvme-stage/Joe/linux-home/models/qwen4-35b-a3b-unbound-exl3-16gb/config.json"
d = json.load(open(p))
t = d.get("text_config", {})
for k in sorted(t.keys()):
    v = t[k]
    if not isinstance(v, (dict, list)):
        print(k, "=", v, flush=True)
print("tie_word_embeddings =", d.get("tie_word_embeddings"), flush=True)
