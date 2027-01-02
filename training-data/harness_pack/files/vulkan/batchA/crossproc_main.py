# ==== AnyChip card 8: cross-processor split matrix (paper test T4).
# One fixed task - batched fp32 dot, rows=1024, k=4096, reps=2 - forced
# onto every subset of the roster {CPU, 9070 XT, 5700 XT, iGPU}: 4
# singles, 6 pairs, 4 triples, the full set. Row-split: each member
# dots its share of rows against the full B vector.
# Per subset we measure: per-member compute time, distribution cost
# (buffer create+upload of the A share and B per GPU member), gather
# cost (sink readback), and two totals - a concurrent model (slowest
# member + joints) and a serial bound (sum + joints). Correctness:
# the combined sink is checked against the fp64 anchor (reps x anchor).
# The Qwen4 decode slice from T4's design is NOT run: it would need a
# loaded model server, and LM Studio stays untouched by house rule.
import base64
import itertools
import json
import math
import os
import struct
import time

import numpy as np

ROWS, K, REPS = 1024, 4096, 2
GROUPS = 256
RESULTS = {"job": "anychip-crossproc-split-matrix",
           "task": {"rows": ROWS, "k": K, "reps": REPS, "fmt": "fp32"},
           "devices": {}, "legs": [], "errors": []}
STEP = [0]
TOTAL = 15


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=splitmatrix done={STEP[0]} total={TOTAL} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


class GpuMember:
    def __init__(self, match, spv):
        self.cx = Compute(match)
        self.pipe, _ = self.cx.make_pipeline(spv, 16)
        self.name = self.cx.device_name

    def run_share(self, a_share, b, rows):
        """Returns (compute_s, distribute_s, gather_s, sink)."""
        cx = self.cx
        t0 = time.perf_counter()
        ba = cx.make_buffer(max(a_share.nbytes, 4))
        ba.write(a_share.tobytes())
        bb = cx.make_buffer(max(b.nbytes, 4))
        bb.write(b.tobytes())
        bo = cx.make_buffer(GROUPS * 4)
        cx.bind(self.pipe, [ba, bb, bo])
        t1 = time.perf_counter()
        cx.run(self.pipe, struct.pack("<IIII", 5, rows, K, 1), GROUPS)
        secs = cx.run(self.pipe, struct.pack("<IIII", 5, rows, K, REPS),
                      GROUPS)
        t2 = time.perf_counter()
        raw = bo.read(GROUPS * 4)
        t3 = time.perf_counter()
        sink = math.fsum(struct.unpack(f"<{GROUPS}f", raw))
        return secs, (t1 - t0), (t3 - t2), sink


def main():
    print("ANYCHIP CARD 8 - CROSS-PROCESSOR SPLIT MATRIX", flush=True)
    gemv_spv = base64.b64decode(GEMV_SPV_B64)
    rng = np.random.default_rng(99)
    A = (rng.standard_normal((ROWS, K)) * 0.05).astype(np.float32)
    B = (rng.standard_normal(K) * 0.3).astype(np.float32)
    anchor1 = float(np.dot(A.astype(np.float64), B.astype(np.float64)).sum())
    anchor = anchor1 * REPS
    print(f"ANCHOR fp64 (reps={REPS}): {anchor}", flush=True)

    members = {}
    try:
        members["cpu"] = {"kind": "cpu", "name": "Ryzen 9 9900X3D (numpy)"}
    except Exception as exc:
        RESULTS["errors"].append(f"cpu: {exc}")
    for key, match in (("9070", "9070"), ("5700", "5700"),
                       ("igpu", "Graphics")):
        try:
            gm = GpuMember(match, gemv_spv)
            members[key] = {"kind": "gpu", "name": gm.name, "gpu": gm}
            print(f"MEMBER {key}: {gm.name} index={gm.cx.device_index}",
                  flush=True)
        except Exception as exc:
            RESULTS["errors"].append(f"{key}: {type(exc).__name__}: {exc}")
            print(f"MEMBER {key} FAILED: {exc}", flush=True)
    RESULTS["devices"] = {k: v["name"] for k, v in members.items()}
    keys = [k for k in ("cpu", "9070", "5700", "igpu") if k in members]

    subsets = []
    for r in (1, 2, 3, 4):
        subsets.extend(itertools.combinations(keys, r))
    elems_total = ROWS * K * REPS
    for subset in subsets:
        label = "+".join(subset)
        try:
            bounds = np.linspace(0, ROWS, len(subset) + 1).astype(int)
            per_member = []
            sink_total = 0.0
            joint = 0.0
            for mi, key in enumerate(subset):
                r0, r1 = int(bounds[mi]), int(bounds[mi + 1])
                share = A[r0:r1]
                m = members[key]
                if m["kind"] == "cpu":
                    t0 = time.perf_counter()
                    s = float(np.dot(share.astype(np.float32), B).sum())
                    # fp32 numpy sink is per-rep; scale to REPS like GPU
                    comp = time.perf_counter() - t0
                    # numpy did 1 rep; run remaining reps for timing honesty
                    t0 = time.perf_counter()
                    for _ in range(REPS - 1):
                        s += float(np.dot(share.astype(np.float32), B).sum())
                    comp += time.perf_counter() - t0
                    per_member.append({"member": key, "rows": r1 - r0,
                                       "compute_s": comp, "distribute_s": 0.0,
                                       "gather_s": 0.0})
                    sink_total += s
                else:
                    secs, dist, gath, sink = m["gpu"].run_share(
                        share, B, r1 - r0)
                    per_member.append({"member": key, "rows": r1 - r0,
                                       "compute_s": secs,
                                       "distribute_s": dist,
                                       "gather_s": gath})
                    joint += dist + gath
                    sink_total += sink
            comp_max = max(p["compute_s"] for p in per_member)
            comp_sum = sum(p["compute_s"] for p in per_member)
            t_conc = comp_max + joint
            t_ser = comp_sum + joint
            rec = {"subset": label, "members": list(subset),
                   "per_member": per_member,
                   "joint_s": joint,
                   "concurrent_s": t_conc, "serial_s": t_ser,
                   "gelem_concurrent": elems_total / t_conc / 1e9,
                   "gelem_serial": elems_total / t_ser / 1e9,
                   "sink": sink_total,
                   "sink_rel_err_vs_anchor": abs(sink_total - anchor)
                   / abs(anchor)}
            RESULTS["legs"].append(rec)
            result_line("leg", {"subset": label,
                                "gelem_concurrent": rec["gelem_concurrent"],
                                "joint_s": joint,
                                "sink_rel_err": rec["sink_rel_err_vs_anchor"]})
        except Exception as exc:
            RESULTS["errors"].append(f"{label}: {type(exc).__name__}: {exc}")
            result_line("leg_error", {"subset": label, "error": str(exc)})
        progress(label)

    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-crossproc.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-CROSSPROC-SPLIT-MATRIX DONE (status=done) ===",
          flush=True)


main()
