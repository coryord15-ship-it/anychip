#!/usr/bin/env python3
"""Discovery 9070XT - job 3: the discovery sweep on REAL tensors.
Kit embedded (version-pinned from ~/workspace/amd-tools). Scores the
full candidate space + house types against brief_incumbents() on the
pooled real samples, then per-tensor for stability. Saves
~/discovery-9070xt/sweep_results.json; prints a compact ranked table."""
import base64, io, json, os, subprocess, sys, tarfile, time
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli"):
    run(f"pkill -f '{pat}'")

KIT_B64 = "TRAINING_PAYLOAD payloads/9dc88618a8df8c91.b64.txt"
OUT = "~/discovery-9070xt"
KIT = OUT + "/kit"
os.makedirs(KIT, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(KIT_B64)), mode="r:gz").extractall(KIT)
sys.path.insert(0, KIT)
os.chdir(KIT)
import format_simulator as fs
import type_sweep as ts

# ---------------- data ----------------
sample_files = sorted(f for f in os.listdir(OUT + "/samples") if f.endswith(".npy"))
per_tensor = {}
for f in sample_files:
    per_tensor[f[:-4]] = np.load(f"{OUT}/samples/{f}").astype(np.float64)
hb(f"samples loaded: {len(per_tensor)} tensors")
pooled_parts = []
for k, a in per_tensor.items():
    idx = np.linspace(0, len(a) - 1, 32768).astype(np.int64)
    pooled_parts.append(a[idx])
pooled = np.concatenate(pooled_parts)
hb(f"pooled values: {len(pooled)}")

# ---------------- candidate space ----------------
space = ts.build_candidate_space([float(v) for v in pooled[:200000]])
cands = {}
def canon(spec):
    s = {k: spec[k] for k in ("kind", "name", "exponent", "mantissa", "bits", "signed",
                              "block_size", "scale") if k in spec}
    if "element" in spec:
        s["element"] = canon(spec["element"])
    return json.dumps(s, sort_keys=True)
for c in space["candidates"]:
    cands[c["name"]] = c
hb(f"generated space: {len(cands)} candidates; selection={space['selection']}")

extras = []
for e, m in ((1, 3), (2, 2), (3, 1), (4, 0)):
    extras.append({"name": f"f5_e{e}m{m}", "exponent": e, "mantissa": m})
for bs in (16, 32, 64):
    for scale in ("e8m0", "fp16", "fp32"):
        extras.append({"kind": "block", "name": f"blk_f8_e4m3p_b{bs}_{scale}",
                       "element": {"name": "f8_e4m3p", "exponent": 4, "mantissa": 3},
                       "block_size": bs, "scale": scale})
    for scale in ("e8m0", "fp16"):
        extras.append({"kind": "block", "name": f"blk_int8el_b{bs}_{scale}",
                       "element": {"kind": "int", "name": "int8el", "bits": 8, "signed": True},
                       "block_size": bs, "scale": scale})
        extras.append({"kind": "block", "name": f"blk_int4el_b{bs}_{scale}",
                       "element": {"kind": "int", "name": "int4el", "bits": 4, "signed": True},
                       "block_size": bs, "scale": scale})
house_names = {}
house = ts.load_house_types(KIT + "/house_types.json")
for h in house:
    nm = h["name"]
    core = {k: h[k] for k in h if k in ("kind", "name", "exponent", "mantissa", "element",
                                        "block_size", "scale", "bits", "signed")}
    if nm in cands:
        if canon(cands[nm]) == canon(core):
            house_names[nm] = h.get("code", nm)
            hb(f"house type {nm} ({h.get('code')}) == generated candidate, deduped")
            continue
        core["name"] = nm + "_house"
        house_names[core["name"]] = h.get("code", nm)
        hb(f"house type {nm} differs from generated same-name spec; entered as {core['name']}")
    else:
        house_names[nm] = h.get("code", nm)
    extras.append(core)
for c in extras:
    if c["name"] in cands and canon(cands[c["name"]]) != canon(c):
        hb(f"extra {c['name']} collides with different spec - skipped")
        continue
    cands[c["name"]] = c
cand_list = list(cands.values())
hb(f"total candidates: {len(cand_list)} (house: {house_names})")

inc_names, inc_specs = ts.brief_incumbents()
hb(f"incumbents: {inc_names} + {[s['name'] for s in inc_specs]}")

# ---------------- pooled sweep ----------------
t0 = time.time()
pooled_list = [float(v) for v in pooled]
result = ts.run_sweep(pooled_list, cand_list, inc_names, inc_specs)
hb(f"pooled sweep done in {time.time()-t0:.0f}s; pareto={result['pareto']}")

# ---------------- per-tensor sweeps ----------------
per_t = {}
for k, a in per_tensor.items():
    t0 = time.time()
    r = ts.run_sweep([float(v) for v in a], cand_list, inc_names, inc_specs)
    per_t[k] = {row["name"]: row["rel_rms_error"] for row in r["results"]}
    hb(f"per-tensor sweep {k} done in {time.time()-t0:.0f}s")

# ---------------- aggregate + print ----------------
import statistics
rows = []
for row in result["results"]:
    med = statistics.median(v[row["name"]] for v in per_t.values()
                            if v.get(row["name"]) is not None)
    worst = max(v[row["name"]] for v in per_t.values() if v.get(row["name"]) is not None)
    rows.append({"name": row["name"], "source": row["source"],
                 "house": house_names.get(row["name"]),
                 "bpv": row["bits_per_value"], "rel_rms": row["rel_rms_error"],
                 "snr_db": row["snr_db"], "ovf": row["overflow_count"],
                 "pareto": row["pareto"], "rank": row["rank"],
                 "med_rel_rms": med, "worst_rel_rms": worst,
                 "vs_incumbent": row["vs_incumbent"], "spec": row.get("spec")})
out = {"dataset": "REAL Qwen4-35B-A3B UD-Q4_K_M GGUF weight tensors (dequantized, gguf-py verified)",
       "pooled_values": len(pooled), "tensors": list(per_tensor.keys()),
       "selection": space["selection"], "house_names": house_names,
       "pareto": result["pareto"], "rows": rows, "per_tensor": per_t}
with open(OUT + "/sweep_results.json", "w") as f:
    json.dump(out, f, indent=1)
hb("sweep_results.json written")

def fmt(v, p="%.3e"):
    return "-" if v is None else (p % v)
print("== RANKED (pooled real data) ==", flush=True)
for r in sorted(rows, key=lambda r: (r["rank"] is None, r["rank"])):
    tag = f" HOUSE:{r['house']}" if r["house"] else ""
    print(f"{r['rank'] if r['rank'] is not None else '-':>3} {r['name']:<28} {r['source']:<9} "
          f"bpv={r['bpv']:>6.3f} rel={fmt(r['rel_rms'])} med={fmt(r['med_rel_rms'])} "
          f"worst={fmt(r['worst_rel_rms'])} ovf={r['ovf']} {'PARETO' if r['pareto'] else ''}{tag}",
          flush=True)
print("PARETO: " + ", ".join(result["pareto"]), flush=True)
hb("JOB3 DONE")
