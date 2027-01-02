# Verify-only follow-up: re-parse the apply job's smoke server log with
# the corrected pattern. In b13721 the loader logs CPU-placed tensors as
# "buffer type overridden to Vulkan_Host" (leg-2 mechanism note: CPU
# tensors land in Vulkan_Host pinned buffers) - the first pass wrongly
# required the literal string "CPU" in the line. Read-only; no load.
import json, re

LOG = r"D:\tools\hot-expert-leg2\apply-smoke-server.log"
DESIGNED = [3, 6, 7, 10, 15, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29,
            31, 32, 34, 36, 37]

log = open(LOG, errors="ignore").read()
ovr = [ln for ln in log.splitlines() if "overridden" in ln]
layers = {}
buffers = {}
for ln in ovr:
    m = re.search(r"blk\.(\d+)\.ffn_(up|down|gate|gate_up)_(?:ch)?exps", ln)
    b = re.search(r"overridden to (\S+)", ln)
    if m:
        layers.setdefault(int(m.group(1)), set()).add(m.group(2))
    if b:
        buffers[b.group(1)] = buffers.get(b.group(1), 0) + 1

seen = sorted(layers)
out = {
    "total_overridden_lines": len(ovr),
    "layers_seen": seen,
    "layers_match_designed": seen == DESIGNED,
    "tensor_kinds_per_layer": {str(k): sorted(v) for k, v in
                               sorted(layers.items())},
    "buffer_targets": buffers,
    "unexpected_layers": [i for i in seen if i not in DESIGNED],
    "missing_layers": [i for i in DESIGNED if i not in seen],
    "sample_lines": [ln.strip()[-150:] for ln in ovr[:3]],
}
print("RESULT " + json.dumps(out))
