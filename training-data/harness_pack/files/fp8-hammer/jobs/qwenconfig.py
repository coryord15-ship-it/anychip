import json
p = "/mnt/nvme-stage/Joe/linux-home/models/qwen4-35b-a3b-unbound-exl3-16gb/config.json"
d = json.load(open(p))
keys = ["hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads",
        "head_dim","intermediate_size","moe_intermediate_size","num_experts",
        "num_experts_per_tok","vocab_size","max_position_embeddings","architectures"]
for k in keys:
    print(k, "=", d.get(k), flush=True)
print("ALLKEYS", sorted(d.keys()), flush=True)
