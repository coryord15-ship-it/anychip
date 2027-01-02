#!/usr/bin/env python3
"""Queue #9 - Break-even solver (Joe-side, stdlib only).

A small, inspectable solver that does the T4/T13-style hand algebra
automatically. Every constant below is copied from a recorded results
file in ~/workspace/anychip-probes/ (named per family). No invented
inputs: where the record holds only two points, the solver says so.

Families:
  A. routing_crossover      - per-workload placement routing (T13/card 14)
  B. phasesplit_thresholds  - mid-request phase-split floor (T13)
  C. split_ledger           - cross-processor split with joints charged (T4)
  D. resident_split         - resident split vs single at equal n-cpu-moe (card 14)
  E. sparsity_skip          - 2:4 skipping kernel vs dense fp32 (card 15)
  F. holdout_packed_order   - fp8_e4m3 vs fp8_e3m4 speed ordering (T9 holdout)

Run: python3 breakeven_solver.py   (prints the validation table)
"""

# ---------------------------------------------------------------- A/B: T13
# Source: RESULTS-phase-split.md + results-phase-split.json
# In-session legs (12,000-token prompt + 512 generated):
T13 = {
    # config: (prefill tok/s, decode tok/s, load wall s)
    "D": {"pp": 517.856378402489, "tg": 45.64868025288118, "load_s": 20.36},
    "P": {"pp": 1508.0895810238094, "tg": 43.512610397282906, "load_s": 29.95},
    "switch_D_to_P_s": 32.04,   # unload 1.93 + load 29.95
    "switch_P_to_D_s": 10.53,   # unload 2.13 + warm load 8.20
    "switch_round_trip_s": 42.57,
    "context_tokens": 16384,
}
# Card 14 reference rates (RESULTS-phase-split.md, RESULTS-resident-split.md):
CARD14 = {"S": {"pp": 485.6, "tg": 44.73}, "R0": {"pp": 1499.2, "tg": 43.07}}


def routing_crossover(pp_a, tg_a, pp_b, tg_b):
    """Prompt/gen ratio where total time on placement A equals B.

    T_A = P/pp_a + G/tg_a ; T_B = P/pp_b + G/tg_b
    Equal when P/G = (1/tg_b - 1/tg_a) / (1/pp_a - 1/pp_b).
    Returns P/G (route to the fast-prefill placement above it), or
    None when one placement dominates on both phases (no crossover).
    """
    num = 1.0 / tg_b - 1.0 / tg_a
    den = 1.0 / pp_a - 1.0 / pp_b
    if den == 0:
        return None
    ratio = num / den
    return ratio if ratio > 0 else None


def phasesplit_thresholds(switch_s, prefill_saving_ms_tok, decode_saving_ms_tok):
    """Floor thresholds for a mid-request switch (KV handoff assumed free).

    Returns (min prompt tokens to beat staying on the decode placement,
             min generated tokens to beat staying on the prefill placement).
    """
    return (switch_s * 1000.0 / prefill_saving_ms_tok,
            switch_s * 1000.0 / decode_saving_ms_tok)


def request_total_s(prompt, gen, pp, tg):
    return prompt / pp + gen / tg


# ---------------------------------------------------------------- C: T4
# Source: RESULTS-crossproc.md + winners.json (splits_pay_only_with_residency)
# Task: batched fp32 dot, rows=1024, k=4096, reps=2 -> 8,388,608 elements,
# 16 MB staged per GPU member.
T4 = {
    "elements": 1024 * 4096 * 2,
    "stage_ms_per_gpu_member": 6.5,      # 6.45 / 6.38 / 7.25 measured
    "compute_gelem_s": {"CPU": 1.8, "9070": 54.5, "5700": 30.9, "iGPU": 11.2},
    # Effective rates with joints charged, concurrent model (recorded):
    "effective_gelem_s": {"CPU": 1.75, "9070": 1.26, "5700": 1.26, "iGPU": 1.05,
                          "CPU+5700": 1.42, "ALL": 0.98},
}


def split_breakeven_repetitions(stage_ms, per_run_saving_ms):
    """Runs a resident split must serve before its one-time staging is
    repaid by a per-run saving. None when the split has no per-run
    saving at all (staging can never amortize)."""
    if per_run_saving_ms <= 0:
        return None
    return stage_ms / per_run_saving_ms


# ---------------------------------------------------------------- D: card 14
# Source: RESULTS-resident-split.md. S vs R at equal --n-cpu-moe 20.
CARD14_SPLIT = {
    "S": {"pp": 485.6, "tg": 44.73},
    "R": {"pp": 469.3, "tg": 38.77},
    "decode_joint_ms_per_token": 3.44,   # 25.80 ms R vs 22.36 ms S
}


# ---------------------------------------------------------------- E: card 15
# Source: RESULTS-sparsityskip.md. (rows, k, dense Gelem/s, skip Gelem/s)
SPARSITY = [
    (1024, 4096, 91.8, 47.5),
    (512, 8192, 104.4, 45.8),
    (2048, 2048, 91.2, 73.4),
    (256, 16384, 97.1, 46.1),
    (4096, 1024, 70.7, 143.2),
]


def loglog_crossover(xs, ys, target=1.0):
    """Break-even x where y crosses `target`, log-log interpolated
    between the two bracketing recorded points. Returns (x, (x1,y1),
    (x2,y2)) or None when no bracket exists. Two-point interpolation
    is labelled as such by the caller - it is not a fit."""
    pts = sorted(zip(xs, ys))
    import math
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        if (y1 - target) * (y2 - target) <= 0 and y1 != y2:
            t = (math.log(target) - math.log(y1)) / (math.log(y2) - math.log(y1))
            return math.exp(math.log(x1) + t * (math.log(x2) - math.log(x1))), (x1, y1), (x2, y2)
    return None


# ---------------------------------------------------------------- F: T9
# Source: results-holdout.json. (rows, k, e4m3 Gelem/s, e3m4 Gelem/s, e5m2)
HOLDOUT = [
    (1024, 4096, 49.72, 45.31, 43.03),
    (512, 8192, 51.62, 44.22, 43.21),
    (2048, 2048, 40.60, 42.32, 47.84),
    (256, 16384, 41.68, 54.07, 42.65),
    (4096, 1024, 38.35, 40.02, 45.37),
]


def main():
    print("=== A. Routing crossover (T13) ===")
    r = routing_crossover(T13["D"]["pp"], T13["D"]["tg"],
                          T13["P"]["pp"], T13["P"]["tg"])
    print(f"in-session rates: P/G crossover = {r:.4f}  (recorded hand algebra: 0.85)")
    r14 = routing_crossover(CARD14["S"]["pp"], CARD14["S"]["tg"],
                            CARD14["R0"]["pp"], CARD14["R0"]["tg"])
    print(f"card-14 rates:    P/G crossover = {r14:.4f}  (recorded hand algebra: 0.62)")
    for gen in (128, 512, 4096):
        print(f"  reply {gen:>5} tok -> crossover prompt {r * gen:8.0f} tok "
              f"(recorded: {{128: 109, 512: 434, 4096: 3474}} -> { {128:109, 512:434, 4096:3474}[gen] })")

    print("\n=== B. Phase-split floor thresholds (T13) ===")
    pre_ms = (1 / T13["D"]["pp"] - 1 / T13["P"]["pp"]) * 1000
    dec_ms = (1 / T13["P"]["tg"] - 1 / T13["D"]["tg"]) * 1000
    print(f"prefill saving {pre_ms:.3f} ms/tok (recorded 1.268); "
          f"decode saving {dec_ms:.3f} ms/tok (recorded 1.075)")
    for sw in (T13["switch_P_to_D_s"], T13["switch_D_to_P_s"], T13["switch_round_trip_s"]):
        p, g = phasesplit_thresholds(sw, pre_ms, dec_ms)
        print(f"  switch {sw:5.2f} s -> prompt > {p:7.0f} tok AND gen > {g:7.0f} tok "
              f"(sum {p + g:7.0f} vs context {T13['context_tokens']})")

    print("\n=== C. T4 split ledger ===")
    eff = T4["effective_gelem_s"]
    best_single = max((v, k) for k, v in eff.items() if "+" not in k and k != "ALL")
    best_split = max((v, k) for k, v in eff.items() if "+" in k or k == "ALL")
    print(f"best single member: {best_single[1]} at {best_single[0]} Gelem/s; "
          f"best split: {best_split[1]} at {best_split[0]} Gelem/s")
    print(f"split pays at 16 MB / {T4['elements']} elements: {best_split[0] > best_single[0]}"
          "  (recorded verdict: no split pays)")
    # Per-run time of a config: elements / (Gelem/s) gives ns; /1e6 -> ms.
    n = T4["elements"]
    def run_ms(rate):
        return n / rate / 1e6
    saving_ms = run_ms(eff["CPU"]) - run_ms(eff["CPU+5700"])
    print(f"per-run: CPU alone {run_ms(eff['CPU']):.2f} ms, best pair "
          f"{run_ms(eff['CPU+5700']):.2f} ms, 9070 alone {run_ms(eff['9070']):.2f} ms")
    print(f"best pair's per-run saving vs the best single member: {saving_ms:+.2f} ms/run")
    print(f"repetitions to amortize one 6.5 ms staging: "
          f"{split_breakeven_repetitions(T4['stage_ms_per_gpu_member'], saving_ms)}"
          "  (None = no per-run saving exists, so residency repetitions cannot rescue it"
          " against the best single member either)")

    print("\n=== D. Resident split (card 14, S vs R) ===")
    rD = routing_crossover(CARD14_SPLIT["S"]["pp"], CARD14_SPLIT["S"]["tg"],
                           CARD14_SPLIT["R"]["pp"], CARD14_SPLIT["R"]["tg"])
    print(f"crossover: {rD}  (R is slower on BOTH phases -> no crossover exists; "
          f"decode joint +{CARD14_SPLIT['decode_joint_ms_per_token']} ms/token is a pure tax)")

    print("\n=== E. Sparsity-skip crossover (card 15) ===")
    aspects = [rows / k for rows, k, _, _ in SPARSITY]
    speeds = [sk / d for _, _, d, sk in SPARSITY]
    for (rows, k, d, sk), a, s in zip(SPARSITY, aspects, speeds):
        print(f"  {rows:>5}x{k:<6} aspect {a:7.4f}  speedup {s:.2f}x")
    co = loglog_crossover(aspects, speeds, 1.0)
    if co:
        x, p1, p2 = co
        print(f"break-even aspect rows/k ~= {x:.2f} (log-log interpolation between "
              f"recorded points {p1} and {p2}; two-point, not a fit)")

    print("\n=== F. Holdout packed ordering (T9): e4m3 vs e3m4 speed ===")
    for rows, k, e43, e34, _ in HOLDOUT:
        print(f"  {rows:>5}x{k:<6} aspect {rows / k:7.4f}  winner: "
              f"{'e4m3' if e43 > e34 else 'e3m4'} ({e43:.1f} vs {e34:.1f} Gelem/s)")
    print("winner sequence by ascending aspect: e3m4, e4m3, e4m3, e3m4, e3m4 -> flips "
          "twice, NOT monotone in aspect: no single break-even point exists in this family.")


if __name__ == "__main__":
    main()
