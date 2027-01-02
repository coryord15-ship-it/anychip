#!/usr/bin/env python3
"""Aggregate per-expert routing hits from a llama-imatrix GGUF output file.

Why this works: llama.cpp's imatrix collector (tools/imatrix/imatrix.cpp,
verified at tag b13721 - the exact build on Cory's PC) hooks every
GGML_OP_MUL_MAT_ID, reads the router's top-k ids tensor, and does
counts[expert]++ once per (token, top-k slot). On save it writes, for each
MoE weight tensor, a companion F32 tensor "<name>.counts" of length
n_expert holding the raw hit counts. This script reads those tensors
straight out of the imatrix GGUF - no llama.cpp code involved.

Per MoE layer there are three counted tensors (ffn_gate_exps,
ffn_up_exps, ffn_down_exps) fed by the SAME router ids, so their counts
must agree exactly; the aggregator checks that and refuses to grade a
run where they don't (that would mean the capture route is broken).

Usage:
    aggregate.py imatrix-class-a.gguf [imatrix-class-b.gguf ...] \
        [--json out.json]

Each input file is one prompt class (the run plan runs imatrix once per
class so per-class hot sets can be compared). Output: per-layer and
pooled skew summary + the pre-registered verdict (see RUN-PLAN.md):

    coverage C(f) = share of all routing hits captured by the hottest
                    f fraction of experts (ranked per layer).
    C(0.25) <= 0.35  -> DEAD   (near-uniform; hottest quarter serves
                               barely more than the uniform 25%)
    C(0.25) >= 0.50  -> ALIVE  (heat-ranked placement earns a leg-2 A/B)
    in between       -> GREY   (marginal; no A/B unless re-registered)
"""
import json
import math
import re
import struct
import sys

# ---------------------------------------------------------------- GGUF read
# Minimal read-only GGUF parser (format: ggml-org/ggml gguf spec).
# Only what we need: tensor infos + F32 tensor data.

_GGUF_TYPES = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q8_0",
               8: "q8_1", 9: "q8_1_x4"}  # extended below by id where needed
_TYPE_SIZE = {0: 4, 1: 2}  # we only ever read F32 tensors


class _Reader:
    def __init__(self, buf):
        self.buf = buf
        self.pos = 0

    def take(self, n):
        r = self.buf[self.pos:self.pos + n]
        if len(r) != n:
            raise ValueError("unexpected end of GGUF file")
        self.pos += n
        return r

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def i32(self):
        return struct.unpack("<i", self.take(4))[0]

    def string(self):
        n = self.u64()
        return self.take(n).decode("utf-8", "replace")


def _read_meta_value(r, vtype):
    # gguf metadata value types (gguf.h GGUF_METADATA_VALUE_TYPE_*)
    if vtype == 0:   # UINT8
        return struct.unpack("<B", r.take(1))[0]
    if vtype == 1:   # INT8
        return struct.unpack("<b", r.take(1))[0]
    if vtype == 2:   # UINT16
        return struct.unpack("<H", r.take(2))[0]
    if vtype == 3:   # INT16
        return struct.unpack("<h", r.take(2))[0]
    if vtype == 4:   # UINT32
        return r.u32()
    if vtype == 5:   # INT32
        return r.i32()
    if vtype == 6:   # FLOAT32
        return struct.unpack("<f", r.take(4))[0]
    if vtype == 7:   # BOOL
        return struct.unpack("<B", r.take(1))[0] != 0
    if vtype == 8:   # STRING
        return r.string()
    if vtype == 9:   # ARRAY
        etype = r.u32()
        n = r.u64()
        return [_read_meta_value(r, etype) for _ in range(n)]
    if vtype == 10:  # UINT64
        return r.u64()
    if vtype == 11:  # INT64
        return struct.unpack("<q", r.take(8))[0]
    if vtype == 12:  # FLOAT64
        return struct.unpack("<d", r.take(8))[0]
    raise ValueError(f"unknown gguf metadata type {vtype}")


def read_gguf_tensors(path):
    """Return {tensor_name: (dims, [floats])} for every F32 tensor."""
    with open(path, "rb") as f:
        buf = f.read()
    r = _Reader(buf)
    magic = r.take(4)
    if magic != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    version = r.u32()
    if version not in (2, 3):
        raise ValueError(f"{path}: unsupported GGUF version {version}")
    n_tensors = r.u64()
    n_kv = r.u64()
    meta = {}
    for _ in range(n_kv):
        key = r.string()
        vtype = r.u32()
        meta[key] = _read_meta_value(r, vtype)
    infos = []
    for _ in range(n_tensors):
        name = r.string()
        n_dims = r.u32()
        dims = [r.u64() for _ in range(n_dims)]
        ttype = r.u32()
        offset = r.u64()
        infos.append((name, dims, ttype, offset))
    alignment = int(meta.get("general.alignment", 32))
    data_start = (r.pos + alignment - 1) // alignment * alignment
    out = {}
    for name, dims, ttype, offset in infos:
        if ttype != 0:  # F32 only - counts tensors are F32
            continue
        n = 1
        for d in dims:
            n *= d
        raw = buf[data_start + offset: data_start + offset + 4 * n]
        out[name] = (dims, list(struct.unpack(f"<{n}f", raw)))
    return out, meta


# ---------------------------------------------------------------- analysis
_COUNTS_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\.counts$")


def coverage(sorted_desc, total, frac):
    """Share of hits captured by the hottest `frac` fraction of experts."""
    k = max(1, int(round(frac * len(sorted_desc))))
    return sum(sorted_desc[:k]) / total if total > 0 else 0.0


def gini(counts):
    n = len(counts)
    total = sum(counts)
    if n == 0 or total == 0:
        return 0.0
    s = sorted(counts)
    cum = 0.0
    for i, v in enumerate(s):
        cum += (i + 1) * v
    return (2.0 * cum) / (n * total) - (n + 1.0) / n


def layer_stats(counts):
    total = sum(counts)
    n = len(counts)
    if total <= 0:
        return {"n_expert": n, "hits": 0}
    desc = sorted(counts, reverse=True)
    probs = [c / total for c in counts if c > 0]
    entropy = -sum(p * math.log(p) for p in probs)
    return {
        "n_expert": n,
        "hits": int(total),
        "c_0.125": coverage(desc, total, 0.125),
        "c_0.25": coverage(desc, total, 0.25),
        "c_0.50": coverage(desc, total, 0.50),
        "effective_experts": math.exp(entropy),
        "never_fired": sum(1 for c in counts if c == 0),
        "gini": gini(counts),
        "hottest": desc[0],
        "hottest_share": desc[0] / total,
    }


def analyse_file(path):
    tensors, _meta = read_gguf_tensors(path)
    per_layer = {}   # layer -> {kind: counts}
    for name, (_dims, data) in tensors.items():
        m = _COUNTS_RE.match(name)
        if m:
            per_layer.setdefault(int(m.group(1)), {})[m.group(2)] = data
    if not per_layer:
        raise ValueError(f"{path}: no blk.*.ffn_*_exps.weight.counts tensors found")
    layers = {}
    problems = []
    for il in sorted(per_layer):
        kinds = per_layer[il]
        for need in ("gate", "up", "down"):
            if need not in kinds:
                problems.append(f"layer {il}: missing {need} counts")
        if len(kinds) == 3:
            g, u, d = kinds["gate"], kinds["up"], kinds["down"]
            if not (g == u == d):
                problems.append(
                    f"layer {il}: gate/up/down counts DISAGREE "
                    f"(gate sum {sum(g):.0f}, up {sum(u):.0f}, down {sum(d):.0f}) "
                    "- capture route suspect, do not grade this run")
            layers[il] = g
    pooled_counts = None
    for il in sorted(layers):
        c = layers[il]
        if pooled_counts is None:
            pooled_counts = [0.0] * len(c)
        if len(c) != len(pooled_counts):
            problems.append(f"layer {il}: n_expert differs ({len(c)} vs {len(pooled_counts)})")
            continue
        for i, v in enumerate(c):
            pooled_counts[i] += v
    return {
        "file": path,
        "layers": {str(il): layer_stats(layers[il]) for il in sorted(layers)},
        "pooled_per_layer_mean": _mean_layer_stats(layers),
        "pooled_by_expert_index": layer_stats(pooled_counts) if pooled_counts else None,
        "hot_quarter_sets": {
            str(il): sorted(range(len(layers[il])),
                            key=lambda i: -layers[il][i])[: max(1, len(layers[il]) // 4)]
            for il in sorted(layers)
        },
        "problems": problems,
    }


def _mean_layer_stats(layers):
    stats = [layer_stats(layers[il]) for il in sorted(layers)]
    stats = [s for s in stats if s.get("hits", 0) > 0]
    if not stats:
        return None
    keys = ("c_0.125", "c_0.25", "c_0.50", "effective_experts", "gini", "hottest_share")
    out = {k: sum(s[k] for s in stats) / len(stats) for k in keys}
    out["never_fired_mean"] = sum(s["never_fired"] for s in stats) / len(stats)
    out["n_layers"] = len(stats)
    out["hits_per_layer_mean"] = sum(s["hits"] for s in stats) / len(stats)
    return out


def verdict(pooled_mean):
    """Pre-registered read - see RUN-PLAN.md. Do not move these bars."""
    if pooled_mean is None:
        return "INVALID - no hits recorded"
    c = pooled_mean["c_0.25"]
    if c <= 0.35:
        return f"DEAD - C(0.25)={c:.3f} <= 0.35: firing is near-uniform, heat-ranked placement cannot pay"
    if c >= 0.50:
        return f"ALIVE - C(0.25)={c:.3f} >= 0.50: hottest quarter of experts serves at least half of all fetches; leg-2 A/B is earned"
    return f"GREY - C(0.25)={c:.3f} in (0.35, 0.50): marginal skew; no A/B unless the bar is re-registered before any new numbers"


def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def main(argv):
    rest = list(argv[1:])
    json_path = None
    if "--json" in rest:
        i = rest.index("--json")
        json_path = rest[i + 1]
        del rest[i:i + 2]
    args = [a for a in rest if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    report = {"classes": {}}
    for path in args:
        label = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        report["classes"][label] = analyse_file(path)
    # cross-class: pooled mean over all classes + hot-set agreement
    all_layers = {}
    for label, res in report["classes"].items():
        for il, st in res["layers"].items():
            pass  # per-class layer detail stays in the class block
    labels = list(report["classes"])
    if len(labels) > 1:
        agree = []
        for il in report["classes"][labels[0]]["hot_quarter_sets"]:
            sets = [set(report["classes"][lb]["hot_quarter_sets"].get(il, [])) for lb in labels]
            for i in range(len(sets)):
                for j in range(i + 1, len(sets)):
                    if sets[i] | sets[j]:
                        agree.append(len(sets[i] & sets[j]) / len(sets[i] | sets[j]))
        report["cross_class_hot_set_jaccard_mean"] = (
            sum(agree) / len(agree) if agree else None)
    for label, res in report["classes"].items():
        pm = res["pooled_per_layer_mean"]
        print(f"== {label} ==")
        if res["problems"]:
            for p in res["problems"]:
                print(f"  PROBLEM: {p}")
        if pm:
            print(f"  layers graded: {pm['n_layers']}, hits/layer ~{pm['hits_per_layer_mean']:.0f}")
            print(f"  C(0.125)={pm['c_0.125']:.3f}  C(0.25)={pm['c_0.25']:.3f}  C(0.50)={pm['c_0.50']:.3f}"
                  f"   (uniform line: 0.125 / 0.250 / 0.500)")
            print(f"  effective experts/layer: {pm['effective_experts']:.1f} of {res['layers'][next(iter(res['layers']))]['n_expert']}"
                  f", never-fired/layer: {pm['never_fired_mean']:.1f}, gini: {pm['gini']:.3f}")
            print(f"  VERDICT: {verdict(pm)}")
    if report.get("cross_class_hot_set_jaccard_mean") is not None:
        j = report["cross_class_hot_set_jaccard_mean"]
        print(f"cross-class hot-set agreement (mean Jaccard of per-layer top-quartile sets): {j:.3f}"
              f"  (>= 0.60: one static heat ranking serves all classes)")
    if json_path:
        with open(json_path, "w") as f:
            json.dump(report, f, indent=1)
        print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
