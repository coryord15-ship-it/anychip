#!/usr/bin/env python3
"""Fabricate synthetic imatrix GGUF files and test aggregate.py against
hand-computed expectations. Run: python3 test_aggregate.py"""
import struct
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aggregate  # noqa: E402


def _s(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors):
    """tensors: {name: [floats]} written as F32 2d [1, n]."""
    out = [b"GGUF", struct.pack("<I", 3),
           struct.pack("<Q", len(tensors)), struct.pack("<Q", 0)]
    infos = []
    data = b""
    offset = 0
    for name, vals in tensors.items():
        infos.append(_s(name) + struct.pack("<I", 2)
                     + struct.pack("<Q", 1) + struct.pack("<Q", len(vals))
                     + struct.pack("<I", 0) + struct.pack("<Q", offset))
        blob = struct.pack(f"<{len(vals)}f", *vals)
        data += blob
        offset += len(blob)
    body = b"".join(out) + b"".join(infos)
    pad = (-len(body)) % 32
    with open(path, "wb") as f:
        f.write(body + b"\x00" * pad + data)


def counts_file(path, layers, break_layer=None):
    t = {}
    for il, counts in enumerate(layers):
        for kind in ("gate", "up", "down"):
            c = list(counts)
            if break_layer == il and kind == "up":
                c[0] += 7  # deliberate disagreement
            t[f"blk.{il}.ffn_{kind}_exps.weight.counts"] = [float(x) for x in c]
        # a non-counts F32 tensor and a non-matching name, must be ignored
        t[f"blk.{il}.ffn_gate_exps.weight"] = [0.0] * 4
    write_gguf(path, t)


def main():
    # layer 0: skewed - expert0 takes 400 of 800 hits (top-2 of 8 = 550/800)
    # layer 1: uniform - 100 each of 800
    # layer 2: medium - geometric-ish decay
    layers = [
        [400, 150, 100, 60, 40, 25, 15, 10],
        [100, 100, 100, 100, 100, 100, 100, 100],
        [200, 160, 130, 110, 80, 60, 40, 20],
    ]
    p1 = os.path.join(HERE, "synthetic-a.gguf")
    counts_file(p1, layers)
    res = aggregate.analyse_file(p1)
    assert not res["problems"], res["problems"]
    pm = res["pooled_per_layer_mean"]
    # hand-computed C(0.25): layer0: (400+150)/800=0.6875 ; layer1: 0.25 ;
    # layer2: (200+160)/800=0.45 ; mean = 0.4625
    assert abs(pm["c_0.25"] - 0.4625) < 1e-6, pm["c_0.25"]
    # C(0.50): layer0: 710/800=0.8875 ; layer1: 0.5 ; layer2: 600/800=0.75
    assert abs(pm["c_0.50"] - (0.8875 + 0.5 + 0.75) / 3) < 1e-6, pm["c_0.50"]
    # verdict for the mixed file: 0.4625 is in the GREY band
    assert aggregate.verdict(pm).startswith("GREY"), aggregate.verdict(pm)
    # uniform-only file must read DEAD
    p2 = os.path.join(HERE, "synthetic-uniform.gguf")
    counts_file(p2, [[100] * 8, [50] * 8])
    res2 = aggregate.analyse_file(p2)
    assert aggregate.verdict(res2["pooled_per_layer_mean"]).startswith("DEAD")
    assert abs(res2["pooled_per_layer_mean"]["effective_experts"] - 8.0) < 1e-6
    # skewed-only file must read ALIVE
    p3 = os.path.join(HERE, "synthetic-skewed.gguf")
    counts_file(p3, [[700, 40, 20, 15, 10, 8, 4, 3]])
    res3 = aggregate.analyse_file(p3)
    assert aggregate.verdict(res3["pooled_per_layer_mean"]).startswith("ALIVE")
    # gate/up disagreement must be flagged, never silently graded
    p4 = os.path.join(HERE, "synthetic-broken.gguf")
    counts_file(p4, layers, break_layer=1)
    res4 = aggregate.analyse_file(p4)
    assert any("DISAGREE" in p for p in res4["problems"]), res4["problems"]
    # CLI end-to-end (two classes -> cross-class jaccard printed)
    r = subprocess.run([sys.executable, os.path.join(HERE, "aggregate.py"),
                        p1, p3, "--json", os.path.join(HERE, "synthetic-report.json")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "VERDICT" in r.stdout and "Jaccard" in r.stdout, r.stdout
    print("all aggregate.py tests passed")
    print(r.stdout)


if __name__ == "__main__":
    main()
