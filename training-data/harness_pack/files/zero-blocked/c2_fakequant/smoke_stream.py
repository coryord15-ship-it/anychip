#!/usr/bin/env python3
"""Local smoke for fq_stream: build a tiny BF16 safetensors checkpoint,
quantize per-layer-masked, verify output values are FP8-representable,
untouched tensors are byte-identical, and the manifest is sane."""
import json, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fq_stream import STFile, write_st, f32_to_bf16, bf16_to_f32
from codec import E4M3FN

rng = np.random.default_rng(3)
tmp = tempfile.mkdtemp()
inp = os.path.join(tmp, 'in'); outp = os.path.join(tmp, 'out')
os.makedirs(inp)
tensors = {}
orig = {}
for name, shape in [('model.layers.0.self_attn.q_proj.weight', (64, 64)),
                    ('model.layers.1.mlp.gate_proj.weight', (64, 64)),
                    ('model.embed_tokens.weight', (128, 64)),
                    ('model.layers.0.input_layernorm.weight', (64,))]:
    w = rng.standard_normal(shape).astype(np.float32) * 0.05
    tensors[name] = ('BF16', shape, f32_to_bf16(w).tobytes())
    orig[name] = bf16_to_f32(f32_to_bf16(w))  # what the reader will see
write_st(os.path.join(inp, 'model.safetensors'), tensors)

r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fq_stream.py'),
                    '--in', inp, '--out', outp, '--layers', '0'], capture_output=True, text=True)
print(r.stdout.strip())
assert r.returncode == 0, r.stderr
st = STFile(os.path.join(outp, 'model.safetensors'))
man = json.load(open(os.path.join(outp, 'manifest.json')))
assert 'model.layers.0.self_attn.q_proj.weight' in man, man.keys()
assert 'model.layers.1.mlp.gate_proj.weight' not in man
assert 'model.embed_tokens.weight' not in man  # skip-re
# layer-0 tensor must equal the codec's per-row fake-quant of the input
w0 = st.tensor_f32('model.layers.0.self_attn.q_proj.weight').astype(np.float64)
w_in = orig['model.layers.0.self_attn.q_proj.weight'].astype(np.float64)
s = (np.abs(w_in).max(axis=1, keepdims=True) / 448.0)
codes = E4M3FN.encode(w_in / s)
expect = bf16_to_f32(f32_to_bf16((E4M3FN.decode(codes) * s).astype(np.float32))).astype(np.float64)
assert np.allclose(w0, expect, atol=1e-9), 'layer-0 output != codec fake-quant of input'
# untouched tensor byte-identical
raw_in = STFile(os.path.join(inp, 'model.safetensors')).tensor_bytes('model.layers.1.mlp.gate_proj.weight')
assert st.tensor_bytes('model.layers.1.mlp.gate_proj.weight').tobytes() == raw_in.tobytes()
print('SMOKE PASS: fq_stream mask, codec fidelity, and byte-passthrough all hold')
