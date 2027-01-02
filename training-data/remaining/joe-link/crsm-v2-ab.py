# crsm-v2-ab.py -- CRSM v2 resolver: RESIDENT vs EVICTED A/B.
#
# Question: is Infinity Cache residency itself worth anything
# to the sync-free v2 resolver? Same store, same resolver code,
# same query batches in both arms -- the ONLY difference is
# whether the 36.1 MB hot tier is sitting in the 64 MB Infinity
# Cache when the timed batch starts.
#
#   Arm A (RESIDENT): batches run back to back in a sustained
#   rotation (one untimed warm-up batch before each timed
#   batch, plus a pre-phase that establishes steady state).
#   Arm B (EVICTED): the eviction flood from combined-cold.py
#   (768 MB of copy traffic through the 64 MB cache) runs
#   before EVERY timed batch, so the tier starts in DRAM
#   every time. Same code, same VRAM -- just no residency.
#
# Arms alternate ABBA across 11 reps per batch size to cancel
# clock drift; medians reported. Batch sizes 8192 and 200000
# (the two sizes with v2 reference numbers: 83,363,106
# lookups/s and 0.013 ms/1k from CRSM-V2-CONCURRENT).
#
# Honesty note built into the design: an evicted batch
# re-warms the tier as it runs (a 200k batch touches nearly
# every edge slot), so arm B measures a cold START, not a
# cache that stays off -- there is no switch for that. The
# ratio A/B is therefore the value of starting warm, which
# is the only residency claim CRSM ever made.
#
# Store construction, make_queries, the CPU reference and
# the v2 resolver are reused verbatim from
# combined-crsm-grid-v2.py. Eviction machinery verbatim from
# combined-cold.py. No GEMM / rocblas in this job.
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SEED = 20261128


def say(m=""):
    print(m, flush=True)


import numpy as np
import torch

say("CRSM v2 A/B: RESIDENT vs EVICTED hot tier -- gfx1201")
say(f"seed: {SEED}")
say(f"torch: {torch.__version__}  hip: {torch.version.hip}")
say(f"device: {torch.cuda.get_device_name(0)}  "
    f"arch: {torch.cuda.get_device_properties(0).gcnArchName}")
import hashlib
import os
with open(os.path.abspath(__file__), "rb") as f:
    say(f"script sha256: "
        f"{hashlib.sha256(f.read()).hexdigest()}")


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


# ---------- CRSM store (job-032 construction, verbatim) ----------
EDGES_PER_MEANING = 8
CTX = 4
MAX_MEANINGS = 4


def build_store(n_concepts, rng, device):
    counts = rng.choice([1, 2, 3, 4], size=n_concepts,
                        p=[0.2, 0.35, 0.3, 0.15]).astype(np.int64)
    m_off = np.zeros(n_concepts + 1, dtype=np.int64)
    np.cumsum(counts, out=m_off[1:])
    n_meanings = int(m_off[-1])
    e_off = np.arange(0, (n_meanings + 1) * EDGES_PER_MEANING,
                      EDGES_PER_MEANING, dtype=np.int64)
    n_edges = n_meanings * EDGES_PER_MEANING
    ranks = rng.permutation(n_concepts).astype(np.int64)
    rank_of = np.empty(n_concepts, dtype=np.int64)
    rank_of[ranks] = np.arange(n_concepts)
    draws = rng.zipf(1.15, size=n_edges).astype(np.int64) - 1
    targets = ranks[draws % n_concepts].astype(np.int32)
    weights = (0.25 + rng.random(n_edges)).astype(np.float32)
    store = {
        "m_off": torch.from_numpy(m_off).to(device),
        "e_off": torch.from_numpy(e_off).to(device),
        "target": torch.from_numpy(targets).to(device),
        "weight": torch.from_numpy(weights).to(device),
        "n_concepts": n_concepts,
        "n_meanings": n_meanings,
        "n_edges": n_edges,
        "np": {"m_off": m_off, "e_off": e_off, "target": targets,
               "weight": weights},
    }
    store["counts_c"] = store["m_off"][1:] - store["m_off"][:-1]
    store["hot_bytes"] = int(sum(store[k].nbytes
                                 for k in ("m_off", "e_off", "target",
                                           "weight")))
    return store


def make_queries(store, n_q, rng):
    npd = store["np"]
    roots = rng.integers(0, store["n_concepts"],
                         size=n_q).astype(np.int64)
    ctx = np.empty((n_q, CTX), dtype=np.int32)
    for i, r in enumerate(roots):
        ms = npd["m_off"][r]
        me = npd["m_off"][r + 1]
        m = int(rng.integers(ms, me))
        es, ee = npd["e_off"][m], npd["e_off"][m + 1]
        near = npd["target"][es:ee]
        ctx[i, 0] = near[rng.integers(0, len(near))]
        ctx[i, 1] = near[rng.integers(0, len(near))]
        ctx[i, 2] = rng.integers(0, 4096)
        ctx[i, 3] = rng.integers(0, store["n_concepts"])
    return roots, ctx


def reference(npd, roots, ctx):
    out_m, out_s = [], []
    for i, r in enumerate(roots):
        best_m, best_s = -1, -1.0
        for m in range(npd["m_off"][r], npd["m_off"][r + 1]):
            s = 0.0
            for e in range(npd["e_off"][m], npd["e_off"][m + 1]):
                if npd["target"][e] in ctx[i]:
                    s += float(npd["weight"][e])
            if s > best_s:
                best_m, best_s = m, s
        out_m.append(best_m)
        out_s.append(best_s)
    return np.array(out_m), np.array(out_s, dtype=np.float32)


# ---------- v2 resolver: sync-free, fixed-shape, preallocated ----
_ws_cache = {}


def get_ws(store, q):
    """Preallocated workspace for one batch size. Built once,
    reused for every call of that size: the timed path performs
    no allocation and no host sync."""
    if q in _ws_cache:
        return _ws_cache[q]
    dev = store["m_off"].device
    e = q * MAX_MEANINGS * EDGES_PER_MEANING
    ws = {
        "starts": torch.empty(q, device=dev, dtype=torch.int64),
        "cnt": torch.empty(q, device=dev, dtype=torch.int64),
        "m_pos": torch.empty(q, MAX_MEANINGS, device=dev,
                             dtype=torch.int64),
        "valid": torch.empty(q, MAX_MEANINGS, device=dev,
                             dtype=torch.bool),
        "nvalid": torch.empty(q, MAX_MEANINGS, device=dev,
                              dtype=torch.bool),
        "gath": torch.empty(e, device=dev, dtype=torch.int64),
        "e_pos": torch.empty(e, device=dev, dtype=torch.int64),
        "slot_of_e": torch.arange(e, device=dev, dtype=torch.int64)
                     // EDGES_PER_MEANING,
        "within_e": torch.arange(e, device=dev, dtype=torch.int64)
                    % EDGES_PER_MEANING,
        "t": torch.empty(e, device=dev, dtype=torch.int32),
        "ctx_e": torch.empty(e, CTX, device=dev,
                             dtype=torch.int32),
        "eqb": torch.empty(e, CTX, device=dev, dtype=torch.bool),
        "matchb": torch.empty(e, device=dev, dtype=torch.bool),
        "matchf": torch.empty(e, device=dev, dtype=torch.float32),
        "w": torch.empty(e, device=dev, dtype=torch.float32),
        "m_sc": torch.empty(q, MAX_MEANINGS, device=dev,
                            dtype=torch.float32),
        "best_score": torch.empty(q, device=dev,
                                  dtype=torch.float32),
        "isbest": torch.empty(q, MAX_MEANINGS, device=dev,
                              dtype=torch.bool),
        "cand": torch.empty(q, MAX_MEANINGS, device=dev,
                            dtype=torch.int64),
        "best_m": torch.empty(q, device=dev, dtype=torch.int64),
        "arange4": torch.arange(MAX_MEANINGS, device=dev,
                                dtype=torch.int64),
        "arange8": torch.arange(EDGES_PER_MEANING, device=dev,
                                dtype=torch.int64),
        "q_idx": torch.arange(q, device=dev, dtype=torch.int64)
                 .repeat_interleave(MAX_MEANINGS
                                    * EDGES_PER_MEANING),
        "nm_buf": torch.full((q, MAX_MEANINGS),
                             store["n_meanings"], device=dev,
                             dtype=torch.int64),
        "neg": torch.tensor(-1e30, device=dev,
                            dtype=torch.float32),
    }
    ws["mpos_flat"] = ws["m_pos"].view(-1)
    ws["w3"] = ws["w"].view(q, MAX_MEANINGS, EDGES_PER_MEANING)
    _ws_cache[q] = ws
    return ws


def resolve2(store, roots_t, ctx_t):
    """Sync-free batched resolver. Writes results into the
    workspace's best_m / best_score buffers and returns them.
    Semantics identical to v1: score of a meaning = sum of its
    edge weights whose target is in the query context; winner =
    highest score, ties broken by lowest meaning id."""
    q = roots_t.shape[0]
    ws = get_ws(store, q)
    torch.index_select(store["m_off"], 0, roots_t,
                       out=ws["starts"])
    torch.index_select(store["counts_c"], 0, roots_t,
                       out=ws["cnt"])
    torch.add(ws["starts"].unsqueeze(1), ws["arange4"],
              out=ws["m_pos"])
    torch.lt(ws["arange4"].unsqueeze(0), ws["cnt"].unsqueeze(1),
             out=ws["valid"])
    torch.logical_not(ws["valid"], out=ws["nvalid"])
    # clamp padded slots to meaning 0 so edge indices stay in
    # bounds; their scores are overwritten with the sentinel
    ws["m_pos"].masked_fill_(ws["nvalid"], 0)
    # edge positions via static slot/within maps: same-shape
    # ops only (a scalar mul into a larger out= gets resized
    # by this torch build instead of broadcast -- avoid it)
    torch.index_select(ws["mpos_flat"], 0, ws["slot_of_e"],
                       out=ws["gath"])
    torch.mul(ws["gath"], EDGES_PER_MEANING, out=ws["gath"])
    torch.add(ws["gath"], ws["within_e"], out=ws["e_pos"])
    torch.index_select(store["target"], 0, ws["e_pos"],
                       out=ws["t"])
    torch.index_select(ctx_t, 0, ws["q_idx"], out=ws["ctx_e"])
    torch.eq(ws["t"].unsqueeze(1), ws["ctx_e"], out=ws["eqb"])
    torch.any(ws["eqb"], 1, out=ws["matchb"])
    ws["matchf"].copy_(ws["matchb"])
    torch.index_select(store["weight"], 0, ws["e_pos"],
                       out=ws["w"])
    torch.mul(ws["w"], ws["matchf"], out=ws["w"])
    torch.sum(ws["w3"], 2, out=ws["m_sc"])
    torch.where(ws["valid"], ws["m_sc"], ws["neg"],
                out=ws["m_sc"])
    torch.amax(ws["m_sc"], 1, out=ws["best_score"])
    torch.eq(ws["m_sc"], ws["best_score"].unsqueeze(1),
             out=ws["isbest"])
    torch.logical_and(ws["isbest"], ws["valid"],
                      out=ws["isbest"])
    torch.where(ws["isbest"], ws["m_pos"], ws["nm_buf"],
                out=ws["cand"])
    torch.amin(ws["cand"], 1, out=ws["best_m"])
    return ws["best_m"], ws["best_score"]


# ---- cache defeat (verbatim from combined-cold.py): no switch
# turns the Infinity Cache off, so an eviction pass (768 MB of
# copy traffic through the 64 MB cache) precedes every evicted
# timed call -- the tier starts in DRAM every time.
EV_N = int(192e6 // 4)
EV_A = torch.empty(EV_N, device="cuda", dtype=torch.float32)
EV_B = torch.empty(EV_N, device="cuda", dtype=torch.float32)


def evict():
    EV_B.copy_(EV_A)
    EV_A.copy_(EV_B)


def time_one(fn):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e)


# ---------- store + gate ------------------------------------------
rng = np.random.default_rng(SEED)
store = build_store(200_000, rng, "cuda")
say(f"CRSM store: {store['n_concepts']} concepts, "
    f"{store['n_meanings']} meanings, {store['n_edges']} edges, "
    f"hot tier {store['hot_bytes']/1e6:.1f} MB")

roots_g, ctx_g = make_queries(store, 300, rng)
rm, _rs = reference(store["np"], roots_g, ctx_g)
bm_g, _ = resolve2(store,
                   torch.from_numpy(roots_g).to("cuda"),
                   torch.from_numpy(ctx_g).to("cuda"))
agree_gate = int((bm_g.cpu().numpy().copy() == rm).sum())
say(f"v2 resolver GATE: {agree_gate}/300 vs CPU reference")
if agree_gate != 300:
    say("!! GATE FAILED -- A/B skipped; this failure is the "
        "result.")
    say("RESULTS JSON:")
    say(json.dumps({"gate": agree_gate}))
    say("CRSM V2 A/B DONE (GATE FAILED)")
    sys.exit(0)

results = {"seed": SEED, "gate_300": agree_gate,
           "store": {"concepts": store["n_concepts"],
                     "meanings": store["n_meanings"],
                     "edges": store["n_edges"],
                     "hot_mb": round(store["hot_bytes"] / 1e6, 1)},
           "sizes": {}}

REPS = 11

for QB, N_BATCHES, PRE in ((8192, 16, 48), (200_000, 3, 2)):
    say("")
    say("=" * 68)
    say(f"BATCH {QB}: building {N_BATCHES} rotating batches")
    say("=" * 68)
    batches = []
    for _ in range(N_BATCHES):
        r_q, c_q = make_queries(store, QB, rng)
        batches.append((torch.from_numpy(r_q).to("cuda"),
                        torch.from_numpy(c_q).to("cuda")))
    bi = [0]

    def nxt():
        rt, ct = batches[bi[0] % len(batches)]
        bi[0] += 1
        return rt, ct

    # clock warm-up + residency pre-phase: untimed rotation
    for _ in range(PRE):
        rt, ct = nxt()
        resolve2(store, rt, ct)
    torch.cuda.synchronize()

    # sanity: identical answers resident vs evicted (full
    # batch compare on rotation batch 0, both sizes)
    rt0, ct0 = batches[0]
    bm_a, bs_a = resolve2(store, rt0, ct0)
    bm_a = bm_a.clone()
    bs_a = bs_a.clone()
    torch.cuda.synchronize()
    evict()
    bm_b, bs_b = resolve2(store, rt0, ct0)
    bm_b = bm_b.clone()
    bs_b = bs_b.clone()
    torch.cuda.synchronize()
    same_m = int((bm_a == bm_b).sum().item())
    score_diff = float((bs_a - bs_b).abs().max().item())
    sanity = {"batch": QB, "best_m_identical": same_m,
              "of": QB, "best_score_max_abs_diff": score_diff}
    say(f"sanity @ {QB}: best_m identical {same_m}/{QB}, "
        f"best_score max abs diff {score_diff}")

    # A/B reps, ABBA order alternation. The eviction flood is
    # enqueued BEFORE the start event records: same-stream
    # ordering guarantees the flood drains before the resolver
    # kernels run, but the events bracket only the resolver
    # (the proven time_one_cold pattern from combined-cold.py).
    t_a, t_b = [], []
    for rep in range(REPS):
        arms = ("A", "B") if rep % 2 == 0 else ("B", "A")
        for arm in arms:
            if arm == "A":
                # resident: one untimed warm-up batch keeps
                # the sustained-stream character, then timed
                rt, ct = nxt()
                resolve2(store, rt, ct)
                torch.cuda.synchronize()
                rt, ct = nxt()
                t_a.append(time_one(
                    lambda: resolve2(store, rt, ct)))
            else:
                # evicted: flood first, then the timed batch
                # starts with the tier in DRAM
                rt, ct = nxt()
                evict()
                t_b.append(time_one(
                    lambda: resolve2(store, rt, ct)))

    med_a = median(t_a)
    med_b = median(t_b)
    rate_a = QB / (med_a / 1e3)
    rate_b = QB / (med_b / 1e3)
    row = {"batch": QB, "reps": REPS,
           "resident_ms_median": round(med_a, 4),
           "evicted_ms_median": round(med_b, 4),
           "resident_lookups_per_s": round(rate_a),
           "evicted_lookups_per_s": round(rate_b),
           "resident_ms_per_1k": round(med_a / QB * 1e3, 4),
           "evicted_ms_per_1k": round(med_b / QB * 1e3, 4),
           "ratio_resident_over_evicted": round(rate_a / rate_b,
                                                3),
           "sanity": sanity,
           "resident_ms_all": [round(x, 4) for x in t_a],
           "evicted_ms_all": [round(x, 4) for x in t_b]}
    results["sizes"][str(QB)] = row
    say(f"RESIDENT: median {med_a:.4f} ms -> {rate_a:,.0f} "
        f"lookups/s ({row['resident_ms_per_1k']} ms/1k)")
    say(f"EVICTED : median {med_b:.4f} ms -> {rate_b:,.0f} "
        f"lookups/s ({row['evicted_ms_per_1k']} ms/1k)")
    say(f"RATIO resident/evicted @ {QB}: "
        f"{row['ratio_resident_over_evicted']}x")
    del batches
    torch.cuda.empty_cache()

say("")
say("RESULTS JSON:")
say(json.dumps(results))
say("CRSM V2 A/B DONE")
