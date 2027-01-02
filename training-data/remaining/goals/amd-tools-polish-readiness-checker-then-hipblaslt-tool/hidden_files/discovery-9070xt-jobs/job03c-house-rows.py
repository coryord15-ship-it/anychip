#!/usr/bin/env python3
"""Discovery 9070XT - job 3c: full score blocks for the house record.
Rebuilds job03's exact pooled value set (same deterministic recipe)
and runs the kit simulator on the two new house candidates plus the
two house incumbents, printing complete score dicts."""
import json, os, subprocess, sys, time
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

OUT = "~/discovery-9070xt"
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs

sample_files = sorted(f for f in os.listdir(OUT + "/samples") if f.endswith(".npy"))
parts = []
for f in sample_files:
    a = np.load(f"{OUT}/samples/{f}").astype(np.float64)
    idx = np.linspace(0, len(a) - 1, 32768).astype(np.int64)
    parts.append(a[idx])
pooled = [float(v) for v in np.concatenate(parts)]
hb(f"pooled rebuilt: {len(pooled)} values from {len(sample_files)} tensors")

SPECS = {
    "blk_int8el_b32_fp16": {"kind": "block", "name": "blk_int8el_b32_fp16",
        "element": {"kind": "int", "name": "int8el", "bits": 8, "signed": True},
        "block_size": 32, "scale": "fp16"},
    "blk_int4el_b32_fp16": {"kind": "block", "name": "blk_int4el_b32_fp16",
        "element": {"kind": "int", "name": "int4el", "bits": 4, "signed": True},
        "block_size": 32, "scale": "fp16"},
    "blk_f8_e3m4_b32_fp16": {"kind": "block", "name": "blk_f8_e3m4_b32_fp16",
        "element": {"name": "f8_e3m4", "exponent": 3, "mantissa": 4},
        "block_size": 32, "scale": "fp16"},
    "f4_e1m2": {"name": "f4_e1m2", "exponent": 1, "mantissa": 2},
}
for nm, spec in SPECS.items():
    sim = fs.simulate_spec(pooled, spec)
    keep = {k: sim[k] for k in ("rms_error", "rel_rms_error", "snr_db", "exact_fraction",
                                "bits_per_value", "overflow_count", "count")}
    print("SCORES " + nm + " " + json.dumps(keep), flush=True)
hb("JOB3C DONE")
