import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_llama_legs.json")))
for d, v in res['bench'].items():
    print(f"== bench {d} rc={v['rc']}\n{v['out'][-800:]}")
for d, v in res['gen'].items():
    print(f"== gen {d} rc={v['rc']}\n{v['out'][-400:]}")
print("== gen_divergence:", res.get('gen_divergence'))
print(f"== hybrid rc={res['hybrid_layer_split']['rc']}\n{res['hybrid_layer_split']['out'][-700:]}")
