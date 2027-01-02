# crsm-v3-layout.py -- CRSM v3: build the CACHE-SHAPED layout
# (Cory's idea, Nov 28 2026) and rerun the resident-vs-evicted
# A/B on it, old layout vs new layout in one session.
#
# The job-032 store was never arranged for the cache: its edge
# targets are Zipf draws over a RANDOM permutation of concepts,
# so the popular core is scattered uniformly through ID space
# and a lookup's neighborhood spans the whole tier. Tonight's
# A/B on that layout: residency ~1.00x @200k, ~1.1-1.4x @8192.
#
# This job:
#   PHASE 1: scatter metrics on the ORIGINAL layout.
#   PHASE 2: a PURE PERMUTATION of the same contents --
#     concepts renumbered in BFS order over the concept graph
#     (seeds = most-referenced concepts first), meanings moved
#     with their concepts (relative order inside a concept
#     preserved), edges untouched in order and weight, targets
#     remapped. Because within-concept meaning order and
#     within-meaning edge order are preserved, every float sum
#     the resolver computes is over an identical sequence and
#     every tie-break resolves identically: the gate below can
#     pass BIT-EXACT, and must.
#   HARD GATE (before any timing): new resolver 300/300 vs
#     the CPU reference on the new store AND 8192/8192
#     agreement with the original-layout v2 resolver on fresh
#     queries, answers inverse-mapped, scores bit-identical.
#     Any failure ends the job with the failure as the result.
#   PHASE 3: resident vs evicted A/B on BOTH layouts with the
#     SAME underlying query batches (new-layout batches are
#     the permutation images of the old ones), 8192 sustained
#     blocks (run-5 design) + 200k single-call ABBA (runs 1/2
#     design), plus resolver-alone throughput per layout.
import hashlib
import json
import os
import sys
import time
from collections import deque

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SEED = 20261128


def say(m=""):
    print(m, flush=True)


import numpy as np
import torch

say("CRSM v3 LAYOUT: cache-shaped reorder + A/B, old vs new")
say(f"seed: {SEED}")
say(f"torch: {torch.__version__}  hip: {torch.version.hip}")
say(f"device: {torch.cuda.get_device_name(0)}  "
    f"arch: {torch.cuda.get_device_properties(0).gcnArchName}")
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
    ws["m_pos"].masked_fill_(ws["nvalid"], 0)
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


# ---- cache defeat (from combined-cold.py / crsm-v2-ab5.py) -----
EV_N = int(192e6 // 4)
EV_A = torch.empty(EV_N, device="cuda", dtype=torch.float32)
EV_B = torch.empty(EV_N, device="cuda", dtype=torch.float32)


def evict():
    EV_B.copy_(EV_A)
    EV_A.copy_(EV_B)


# ---------- scatter metrics ---------------------------------------
def walk_pairs(npd, roots):
    """For each query root: the edge targets its walk touches
    (targets of every edge of every meaning of the root).
    Returns (root_of_ref, target_of_ref, query_of_ref)."""
    m_off, target = npd["m_off"], npd["target"]
    counts = m_off[roots + 1] - m_off[roots]
    total_m = int(counts.sum())
    offs = np.zeros(len(roots) + 1, dtype=np.int64)
    np.cumsum(counts, out=offs[1:])
    base = np.repeat(m_off[roots] - offs[:-1], counts)
    m_ids = base + np.arange(total_m, dtype=np.int64)
    e_ids = (m_ids[:, None] * EDGES_PER_MEANING
             + np.arange(EDGES_PER_MEANING)).ravel()
    q_of = np.repeat(np.arange(len(roots)), counts
                     * EDGES_PER_MEANING)
    return (np.repeat(roots, counts * EDGES_PER_MEANING),
            target[e_ids], q_of, e_ids)


def scatter_metrics(npd, sample_roots, batch_roots_list, label):
    """Locality metrics for one layout, in that layout's own ID
    space. sample_roots: the standard 200k query sample (roots
    in this layout's space). batch_roots_list: root arrays of
    the standard batches (8192 and 200k) in this space."""
    m_off, e_off, target = (npd["m_off"], npd["e_off"],
                            npd["target"])
    C = len(m_off) - 1
    out = {"layout": label}
    # M1a: mean |src - target| over ALL edges
    counts_c = m_off[1:] - m_off[:-1]
    concept_of_meaning = np.repeat(np.arange(C), counts_c)
    src_all = np.repeat(concept_of_meaning, EDGES_PER_MEANING)
    d_all = np.abs(src_all - target.astype(np.int64))
    out["m1_mean_abs_id_dist_all_edges"] = round(
        float(d_all.mean()), 1)
    # walk metrics over the standard query sample
    r_of, t_of, q_of, _e = walk_pairs(npd, sample_roots)
    d_walk = np.abs(r_of - t_of)
    out["m1_mean_abs_id_dist_walk"] = round(
        float(d_walk.mean()), 1)
    out["m1_median_abs_id_dist_walk"] = round(
        float(np.median(d_walk)), 1)
    # M2: per-query neighborhood span over {root} + walk targets
    hi = sample_roots.astype(np.int64).copy()
    lo = sample_roots.astype(np.int64).copy()
    np.maximum.at(hi, q_of, t_of)
    np.minimum.at(lo, q_of, t_of)
    span = hi - lo
    out["m2_mean_neighborhood_span"] = round(float(span.mean()), 1)
    out["m2_median_neighborhood_span"] = round(
        float(np.median(span)), 1)
    # M4b: fraction of walk references within +-4096 IDs of root
    out["m4b_frac_walk_refs_within_4096"] = round(
        float((d_walk <= 4096).mean()), 4)
    # M4a: span of the 4096 most-referenced concepts (references
    # = in-degree as a target + root frequency in the sample)
    in_deg = np.bincount(target.astype(np.int64), minlength=C)
    root_freq = np.bincount(sample_roots, minlength=C)
    ref = in_deg + root_freq
    top = np.argsort(-ref, kind="stable")[:4096]
    out["m4a_top4096_referenced_id_span"] = int(
        top.max() - top.min() + 1)
    # M3: distinct 128B cache lines the resolver actually reads
    # per batch (m_off pair + e_off pair + target + weight
    # blocks; arrays are disjoint allocations, lines summed)
    tier_lines = int(sum(npd[k].nbytes for k in
                         ("m_off", "e_off", "target", "weight"))
                     // 128)
    out["tier_lines_128b"] = tier_lines
    for tag, broots in batch_roots_list:
        counts = m_off[broots + 1] - m_off[broots]
        total_m = int(counts.sum())
        offs = np.zeros(len(broots) + 1, dtype=np.int64)
        np.cumsum(counts, out=offs[1:])
        base = np.repeat(m_off[broots] - offs[:-1], counts)
        m_ids = base + np.arange(total_m, dtype=np.int64)
        e_ids = (m_ids[:, None] * EDGES_PER_MEANING
                 + np.arange(EDGES_PER_MEANING)).ravel()
        lines = (len(np.unique(np.concatenate(
                    (broots // 16, (broots + 1) // 16))))
                 + len(np.unique(np.concatenate(
                    (m_ids // 16, (m_ids + 1) // 16))))
                 + 2 * len(np.unique(e_ids // 32)))
        out[f"m3_lines_batch_{tag}"] = int(lines)
        out[f"m3_footprint_mb_batch_{tag}"] = round(
            lines * 128 / 1e6, 2)
        out[f"m3_pct_of_tier_batch_{tag}"] = round(
            100.0 * lines / tier_lines, 1)
    return out


# ---------- the permutation (Phase 2) ------------------------------
def build_permutation(npd, sample_roots):
    """BFS order over the concept graph. Seeds: concepts in
    descending reference count (in-degree + root frequency in
    the standard sample). Each concept's neighbors are ordered
    by descending reference count, so the hot core is pulled in
    first and co-visited concepts land adjacent.
    Returns (new_id, old_at_new): new_id[old] = new position."""
    m_off, target = npd["m_off"], npd["target"]
    C = len(m_off) - 1
    counts_c = m_off[1:] - m_off[:-1]
    concept_of_meaning = np.repeat(np.arange(C), counts_c)
    edge_src = np.repeat(concept_of_meaning, EDGES_PER_MEANING)
    in_deg = np.bincount(target.astype(np.int64), minlength=C)
    root_freq = np.bincount(sample_roots, minlength=C)
    ref = in_deg + root_freq
    # adjacency: unique (src, tgt) pairs, neighbors ref-sorted
    order = np.lexsort((target, -ref[target.astype(np.int64)],
                        edge_src))
    src_s = edge_src[order]
    tgt_s = target[order].astype(np.int64)
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = ((src_s[1:] != src_s[:-1])
                | (tgt_s[1:] != tgt_s[:-1]))
    src_u = src_s[keep]
    tgt_u = tgt_s[keep]
    adj_off = np.zeros(C + 1, dtype=np.int64)
    np.cumsum(np.bincount(src_u, minlength=C), out=adj_off[1:])
    tgt_list = tgt_u.tolist()
    adj = adj_off.tolist()
    seeds = np.argsort(-ref, kind="stable").tolist()
    new_id = np.empty(C, dtype=np.int64)
    old_at_new = np.empty(C, dtype=np.int64)
    visited = bytearray(C)
    pos = 0
    for s in seeds:
        if visited[s]:
            continue
        visited[s] = 1
        dq = deque([s])
        while dq:
            c = dq.popleft()
            new_id[c] = pos
            old_at_new[pos] = c
            pos += 1
            for nb in tgt_list[adj[c]:adj[c + 1]]:
                if not visited[nb]:
                    visited[nb] = 1
                    dq.append(nb)
    assert pos == C, f"BFS visited {pos} of {C}"
    return new_id, old_at_new


def permute_store(store, new_id, old_at_new):
    """Pure permutation of the store's contents. Meanings keep
    their relative order inside each concept; edges keep their
    order inside each meaning; weights follow their edges;
    targets are remapped through the concept permutation."""
    npd = store["np"]
    m_off, e_off, target, weight = (npd["m_off"], npd["e_off"],
                                    npd["target"], npd["weight"])
    C = store["n_concepts"]
    M = store["n_meanings"]
    E = store["n_edges"]
    counts_c = m_off[1:] - m_off[:-1]
    counts_new = counts_c[old_at_new]
    m_off_new = np.zeros(C + 1, dtype=np.int64)
    np.cumsum(counts_new, out=m_off_new[1:])
    assert int(m_off_new[-1]) == M
    concept_of_meaning = np.repeat(np.arange(C), counts_c)
    within = np.arange(M) - m_off[concept_of_meaning]
    new_m = (m_off_new[new_id[concept_of_meaning]] + within)
    inv_m = np.empty(M, dtype=np.int64)
    inv_m[new_m] = np.arange(M)
    old_e = np.arange(E)
    new_e = new_m[old_e // EDGES_PER_MEANING] * EDGES_PER_MEANING \
        + (old_e % EDGES_PER_MEANING)
    target_new = np.empty(E, dtype=np.int32)
    weight_new = np.empty(E, dtype=np.float32)
    target_new[new_e] = new_id[target.astype(np.int64)]
    weight_new[new_e] = weight
    e_off_new = np.arange(0, (M + 1) * EDGES_PER_MEANING,
                          EDGES_PER_MEANING, dtype=np.int64)
    # content checks: pure permutation, nothing created or lost
    assert np.array_equal(np.sort(weight_new), np.sort(weight))
    assert np.array_equal(
        np.sort(target_new.astype(np.int64)),
        np.sort(new_id[target.astype(np.int64)]))
    np_new = {"m_off": m_off_new, "e_off": e_off_new,
              "target": target_new, "weight": weight_new}
    out = {
        "m_off": torch.from_numpy(m_off_new).to("cuda"),
        "e_off": torch.from_numpy(e_off_new).to("cuda"),
        "target": torch.from_numpy(target_new).to("cuda"),
        "weight": torch.from_numpy(weight_new).to("cuda"),
        "n_concepts": C, "n_meanings": M, "n_edges": E,
        "np": np_new,
    }
    out["counts_c"] = out["m_off"][1:] - out["m_off"][:-1]
    out["hot_bytes"] = int(sum(out[k].nbytes
                               for k in ("m_off", "e_off", "target",
                                         "weight")))
    assert out["hot_bytes"] == store["hot_bytes"]
    return out, inv_m


# ---------- A/B machinery (per layout) ------------------------------
def audit(xs, lo_b, hi_b):
    lo = [x for x in xs if x < lo_b]
    hi = [x for x in xs if x > hi_b]
    clean = [x for x in xs if lo_b <= x <= hi_b]
    return {"n": len(xs), "n_below": len(lo), "n_above": len(hi),
            "median_all": round(median(xs), 4),
            "median_clean": round(median(clean), 4)
            if clean else None,
            "min": round(min(xs), 4), "max": round(max(xs), 4)}


def run_ab(store, batches_t, big_t, tag):
    QB = 8192
    res = {"layout": tag}
    for i in range(3):
        resolve2(store, *batches_t[i % len(batches_t)])
    resolve2(store, *big_t)
    torch.cuda.synchronize()

    # sanity: eviction must never change an answer
    for nm, (rt, ct) in (("8192", batches_t[0]), ("200k", big_t)):
        bm_a, bs_a = resolve2(store, rt, ct)
        bm_a, bs_a = bm_a.clone(), bs_a.clone()
        torch.cuda.synchronize()
        evict()
        bm_b, bs_b = resolve2(store, rt, ct)
        bm_b, bs_b = bm_b.clone(), bs_b.clone()
        torch.cuda.synchronize()
        res[f"sanity_{nm}"] = {
            "best_m_identical": int((bm_a == bm_b).sum().item()),
            "of": int(rt.shape[0]),
            "best_score_max_abs_diff": float(
                (bs_a - bs_b).abs().max().item())}
        say(f"  [{tag}] sanity @ {nm}: "
            f"{res[f'sanity_{nm}']['best_m_identical']}/"
            f"{res[f'sanity_{nm}']['of']} identical, score diff "
            f"{res[f'sanity_{nm}']['best_score_max_abs_diff']}")

    # ---- batch 8192: sustained blocks (run-5 design) ----
    bi = [0]

    def nxt():
        rt, ct = batches_t[bi[0] % len(batches_t)]
        bi[0] += 1
        return rt, ct

    def block_resident():
        for _ in range(8):
            resolve2(store, *nxt())
        torch.cuda.synchronize()
        evs = []
        t0 = time.perf_counter()
        t_end = t0 + 4.0
        n = 0
        while time.perf_counter() < t_end:
            rt, ct = nxt()
            if n % 10 == 0:
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                resolve2(store, rt, ct)
                e.record()
                evs.append((s, e))
            else:
                resolve2(store, rt, ct)
            n += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return [s.elapsed_time(e) for s, e in evs], n * QB / dt

    def block_evicted():
        evict()
        torch.cuda.synchronize()
        evs = []
        t0 = time.perf_counter()
        t_end = t0 + 4.0
        n = 0
        while time.perf_counter() < t_end:
            rt, ct = nxt()
            evict()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            resolve2(store, rt, ct)
            e.record()
            evs.append((s, e))
            n += 1
        torch.cuda.synchronize()
        return [s.elapsed_time(e) for s, e in evs]

    sa, sb, wall = [], [], []
    for arm in ("A", "B", "B", "A"):
        if arm == "A":
            samples, wr = block_resident()
            sa += samples
            wall.append(wr)
        else:
            sb += block_evicted()
        say(f"  [{tag}] 8192 block {arm} done "
            f"(pooled A={len(sa)} B={len(sb)})")
    au_a, au_b = audit(sa, 0.02, 1.0), audit(sb, 0.02, 1.0)
    med_a, med_b = au_a["median_clean"], au_b["median_clean"]
    res["ab_8192"] = {
        "audit_resident": au_a, "audit_evicted": au_b,
        "resident_ms": med_a, "evicted_ms": med_b,
        "resident_per_s": round(QB / (med_a / 1e3)),
        "evicted_per_s": round(QB / (med_b / 1e3)),
        "ratio": round((QB / (med_a / 1e3))
                       / (QB / (med_b / 1e3)), 3),
        "resident_wall_per_s": round(median(wall))}
    say(f"  [{tag}] 8192: resident {med_a:.4f} ms "
        f"({res['ab_8192']['resident_per_s']:,}/s) vs evicted "
        f"{med_b:.4f} ms ({res['ab_8192']['evicted_per_s']:,}/s)"
        f" -> ratio {res['ab_8192']['ratio']}x")

    # ---- batch 200k: single timed calls, ABBA (runs 1/2) ----
    rt_big, ct_big = big_t

    def time_one():
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        resolve2(store, rt_big, ct_big)
        e.record()
        e.synchronize()
        return s.elapsed_time(e)

    for _ in range(3):
        time_one()
    ta, tb = [], []
    for i in range(11):
        arms = ("A", "B") if i % 2 == 0 else ("B", "A")
        for arm in arms:
            if arm == "A":
                ta.append(time_one())
            else:
                evict()
                tb.append(time_one())
    au2a, au2b = audit(ta, 0.5, 10.0), audit(tb, 0.5, 10.0)
    m2a, m2b = au2a["median_clean"], au2b["median_clean"]
    res["ab_200k"] = {
        "audit_resident": au2a, "audit_evicted": au2b,
        "resident_ms": m2a, "evicted_ms": m2b,
        "resident_per_s": round(200000 / (m2a / 1e3)),
        "evicted_per_s": round(200000 / (m2b / 1e3)),
        "ratio": round((200000 / (m2a / 1e3))
                       / (200000 / (m2b / 1e3)), 3)}
    say(f"  [{tag}] 200k: resident {m2a:.4f} ms "
        f"({res['ab_200k']['resident_per_s']:,}/s) vs evicted "
        f"{m2b:.4f} ms ({res['ab_200k']['evicted_per_s']:,}/s)"
        f" -> ratio {res['ab_200k']['ratio']}x")

    # ---- resolver alone (resident), both batch sizes ----
    for _ in range(5):
        resolve2(store, *nxt())
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < 5.0:
        resolve2(store, *nxt())
        n += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res["alone_8192_per_s"] = round(n * QB / dt)
    ts = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        resolve2(store, rt_big, ct_big)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    res["alone_200k_ms_per_1k"] = round(median(ts) / 200.0
                                        * 1000.0, 3)
    res["alone_200k_per_s"] = round(200000 / median(ts))
    say(f"  [{tag}] resolver alone: "
        f"{res['alone_8192_per_s']:,}/s @8192; "
        f"{res['alone_200k_ms_per_1k']} ms/1k @200k")
    return res


# ---------- main -----------------------------------------------------
results = {"seed": SEED, "job": "crsm-v3-layout"}
rng_main = np.random.default_rng(SEED)
store_old = build_store(200_000, rng_main, "cuda")
say(f"store: {store_old['n_concepts']} concepts, "
    f"{store_old['n_meanings']} meanings, "
    f"{store_old['n_edges']} edges, hot tier "
    f"{store_old['hot_bytes']/1e6:.1f} MB")
results["store"] = {"concepts": store_old["n_concepts"],
                    "meanings": store_old["n_meanings"],
                    "edges": store_old["n_edges"],
                    "hot_mb": round(store_old["hot_bytes"] / 1e6, 1)}

# deterministic query streams (original ID space)
rng_sample = np.random.default_rng(SEED + 777)
sample_roots, sample_ctx = make_queries(store_old, 200_000,
                                        rng_sample)
rng_gate = np.random.default_rng(SEED + 555)
gate_roots, gate_ctx = make_queries(store_old, 300, rng_gate)
rng_fresh = np.random.default_rng(SEED + 999)
fresh_roots, fresh_ctx = make_queries(store_old, 8192, rng_fresh)
rng_batch = np.random.default_rng(SEED + 333)
batches_np = [make_queries(store_old, 8192, rng_batch)
              for _ in range(16)]
big_np = make_queries(store_old, 200_000, rng_batch)
say("query streams built")

say("")
say("=" * 68)
say("PHASE 1 -- scatter metrics, ORIGINAL layout")
say("=" * 68)
met_old = scatter_metrics(
    store_old["np"], sample_roots,
    [("8192", batches_np[0][0]), ("200000", big_np[0])],
    "original")
results["metrics_original"] = met_old
say(json.dumps(met_old, indent=1))

say("")
say("=" * 68)
say("PHASE 2 -- BFS permutation + HARD GATE")
say("=" * 68)
t0 = time.time()
new_id, old_at_new = build_permutation(store_old["np"],
                                       sample_roots)
store_new, inv_m = permute_store(store_old, new_id, old_at_new)
say(f"permutation built in {time.time()-t0:.1f}s; new store hot "
    f"tier {store_new['hot_bytes']/1e6:.1f} MB")
results["permutation_seconds"] = round(time.time() - t0, 1)

gate = {}
# G0: original resolver vs CPU reference (harness sanity)
rm0, _ = reference(store_old["np"], gate_roots, gate_ctx)
bm0, _ = resolve2(store_old,
                  torch.from_numpy(gate_roots).to("cuda"),
                  torch.from_numpy(gate_ctx).to("cuda"))
gate["old_vs_cpu_ref_300"] = int(
    (bm0.cpu().numpy().copy() == rm0).sum())
say(f"G0 original resolver vs CPU ref: "
    f"{gate['old_vs_cpu_ref_300']}/300")
# G1: new resolver vs CPU reference on the NEW store
rng_gate2 = np.random.default_rng(SEED + 556)
g2_roots, g2_ctx = make_queries(store_new, 300, rng_gate2)
rm1, _ = reference(store_new["np"], g2_roots, g2_ctx)
bm1, _ = resolve2(store_new,
                  torch.from_numpy(g2_roots).to("cuda"),
                  torch.from_numpy(g2_ctx).to("cuda"))
gate["new_vs_cpu_ref_300"] = int(
    (bm1.cpu().numpy().copy() == rm1).sum())
say(f"G1 new resolver vs CPU ref (new store): "
    f"{gate['new_vs_cpu_ref_300']}/300")
# G2: fresh 8192 -- old answers vs new answers inverse-mapped
bm_old, bs_old = resolve2(
    store_old, torch.from_numpy(fresh_roots).to("cuda"),
    torch.from_numpy(fresh_ctx).to("cuda"))
bm_old_np = bm_old.cpu().numpy().copy()
bs_old_np = bs_old.cpu().numpy().copy()
fr_new = new_id[fresh_roots]
fc_new = new_id[fresh_ctx.astype(np.int64)].astype(np.int32)
bm_new, bs_new = resolve2(
    store_new, torch.from_numpy(fr_new).to("cuda"),
    torch.from_numpy(fc_new).to("cuda"))
bm_back = inv_m[bm_new.cpu().numpy().copy()]
bs_new_np = bs_new.cpu().numpy().copy()
gate["agree_8192_best_m"] = int((bm_back == bm_old_np).sum())
gate["agree_8192_of"] = 8192
gate["score_max_abs_diff"] = float(
    np.abs(bs_new_np - bs_old_np).max())
gate["score_exact_frac"] = round(
    float((bs_new_np == bs_old_np).mean()), 6)
say(f"G2 agreement old vs new (inverse-mapped): "
    f"{gate['agree_8192_best_m']}/8192 best_m; score max abs "
    f"diff {gate['score_max_abs_diff']}; exact-score frac "
    f"{gate['score_exact_frac']}")
results["gate"] = gate
gate_pass = (gate["old_vs_cpu_ref_300"] == 300
             and gate["new_vs_cpu_ref_300"] == 300
             and gate["agree_8192_best_m"] == 8192
             and gate["score_max_abs_diff"] == 0.0)
results["gate_pass"] = gate_pass
if not gate_pass:
    say("!! GATE FAILED -- no timing taken. The failure above "
        "is the result.")
    say("RESULTS JSON:")
    say(json.dumps(results))
    say("CRSM V3 LAYOUT DONE (GATE FAILED)")
    sys.exit(0)
say("GATE PASSED (bit-exact)")

say("")
say("=" * 68)
say("PHASE 3 -- scatter metrics, NEW layout")
say("=" * 68)
sample_roots_new = new_id[sample_roots]
batches_roots_new = [(str(sz), new_id[r])
                     for sz, (r, _c) in
                     (("8192", batches_np[0]), ("200000", big_np))]
met_new = scatter_metrics(store_new["np"], sample_roots_new,
                          batches_roots_new, "reordered")
results["metrics_new"] = met_new
say(json.dumps(met_new, indent=1))

say("")
say("=" * 68)
say("PHASE 4 -- A/B resident vs evicted, BOTH layouts")
say("=" * 68)


def to_torch(pairs):
    return [(torch.from_numpy(r).to("cuda"),
             torch.from_numpy(c).to("cuda")) for r, c in pairs]


batches_old_t = to_torch(batches_np)
big_old_t = (torch.from_numpy(big_np[0]).to("cuda"),
             torch.from_numpy(big_np[1]).to("cuda"))
batches_new_np = [(new_id[r],
                   new_id[c.astype(np.int64)].astype(np.int32))
                  for r, c in batches_np]
big_new_np = (new_id[big_np[0]],
              new_id[big_np[1].astype(np.int64)].astype(np.int32))
batches_new_t = to_torch(batches_new_np)
big_new_t = (torch.from_numpy(big_new_np[0]).to("cuda"),
             torch.from_numpy(big_new_np[1]).to("cuda"))

say("-- A/B on ORIGINAL layout --")
results["ab_original"] = run_ab(store_old, batches_old_t,
                                big_old_t, "original")
say("-- A/B on NEW layout --")
results["ab_new"] = run_ab(store_new, batches_new_t,
                           big_new_t, "reordered")

say("")
say("RESULTS JSON:")
say(json.dumps(results))
say("CRSM V3 LAYOUT DONE")
