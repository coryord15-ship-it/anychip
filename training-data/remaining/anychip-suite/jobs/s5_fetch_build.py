import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_llama_build.json")))
for k in ('cmake', 'build', 'devices', 'device_names', 'gguf'):
    print(f"== {k}: {str(res.get(k))[:400]}")
for k in res:
    if k.startswith('smoke'):
        print(f"== {k}: rc={res[k]['rc']}\n{res[k]['out'][-700:]}")
