import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_recon.json")))
for k in ('llama_tree', 'llama_builds', 'fp8_type_in_tree', 'gguf_files'):
    print(f"===== {k}\n{str(res.get(k))[:2500]}")
