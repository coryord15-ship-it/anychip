#!/usr/bin/env python3
"""Lane 4 job04b: verify the rebuilt F16 master (job04's dequant succeeded,
rc=0, 112.81 GB; its in-job GGUFReader verify crashed on the agent python's
missing numpy - the campaign's known interpreter note). This job re-execs
under /usr/bin/python3 (numpy present) and verifies size + tensor count +
class counts from the master itself."""
import json, os, sys, time
os.nice(10)
try:
    import numpy  # noqa: F401
except ImportError:
    if not os.environ.get("V_REEXEC"):
        os.environ["V_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise
def out(s=""): print(s, flush=True)
F16 = "/mnt/nvme-stage/auth-work/phase2/qwen4-f16.gguf"
sz = os.path.getsize(F16)
out(f"F16 master size: {sz} B = {sz/1e9:.2f} GB")
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
from gguf import GGUFReader
rd = GGUFReader(F16)
names = [t.name for t in rd.tensors]
out(f"TENSORS: {len(names)}")
import collections
def is_hc(n):
    return ".hc_" in n or n.startswith("output_hc_") or ".nextn.hc_head_" in n
cls = collections.Counter()
for t in rd.tensors:
    n = t.name; nd = len(t.shape)
    if is_hc(n): cls["hyperconnection"] += 1
    elif nd == 3: cls["routed_experts_3d"] += 1
    elif "_shexp" in n: cls["shared_expert"] += 1
    elif n.endswith("ffn_gate_inp.weight"): cls["router"] += 1
    elif ".ssm_" in n or ".attn_qkv_gate." in n: cls["deltanet"] += 1
    elif ".attn_" in n or ".indexer." in n: cls["attention"] += 1
    else: cls["other_dense"] += 1
out("CLASS COUNTS (F16 master): " + json.dumps(dict(cls)))
st = os.statvfs("/mnt/nvme-stage")
out(f"NVMe free: {st.f_bavail * st.f_frsize / 1e9:.0f} GB")
out("JOB04B DONE")
