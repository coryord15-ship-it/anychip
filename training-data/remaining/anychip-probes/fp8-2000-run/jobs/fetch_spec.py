#!/usr/bin/env python3
import json, os
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/attn_spec.json')))
print(json.dumps(d)[:2500], flush=True)
a = json.load(open(os.path.expanduser('~/fp8-2000-run-out/serve_llama.json')))
f16 = a['glim_f16_txt']; q8 = a['glim_q8kv_txt']
div = next((i for i, (x, y) in enumerate(zip(f16, q8)) if x != y), None)
print('llama texts: f16 chars', len(f16), 'q8 chars', len(q8), 'first char divergence', div, flush=True)
print('DONE', flush=True)
