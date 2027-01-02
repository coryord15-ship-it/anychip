import json
p = "/mnt/nvme-stage/Joe/linux-home/models/qwen4-35b-a3b-unbound-exl3-16gb/config.json"
t = json.load(open(p))["text_config"]
for k in ["hidden_size","head_dim","intermediate_size","linear_num_key_heads","linear_num_value_heads",
          "linear_key_head_dim","full_attention_interval","layer_types","shared_expert_intermediate_size",
          "moe_intermediate_size","num_attention_heads","num_key_value_heads","vocab_size"]:
    print(k, "=", t.get(k), flush=True)
lt = t.get("layer_types")
if lt: print("layer_types counts:", {x: lt.count(x) for x in set(lt)}, flush=True)
