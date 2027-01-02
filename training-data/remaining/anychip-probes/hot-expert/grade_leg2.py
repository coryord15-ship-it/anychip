#!/usr/bin/env python3
"""Grade hot-expert leg 2 against the pre-registered bars in
RESULTS-LEG2.md. Input: the wait_submit log (RESULT lines) or a
leg2-results.json. Prints medians, stock spreads, per-cell grades,
and arm verdicts. Bars: WIN >= +3%, LOSE <= -3% vs stock median;
cell-metric NOISY if stock's own round spread > 6%."""
import json, re, statistics, sys

cells = []
loads = []
src = open(sys.argv[1]).read()
for m in re.finditer(r"RESULT (\{.*\})", src):
    try:
        rec = json.loads(m.group(1))
    except Exception:
        continue
    if rec.get("kind") == "cell":
        cells.append(rec)
    elif rec.get("kind") == "loaded":
        loads.append(rec)
if not cells and "{" in src:  # maybe a raw results json
    try:
        data = json.loads(src)
        cells = data.get("cells", [])
        loads = data.get("loads", [])
    except Exception:
        pass

CLASSES = ["coding", "prose", "json", "math"]
ARMS = ["stock", "pooled", "heat-coding", "heat-prose", "heat-json",
        "heat-math", "cache"]


def med(vals):
    return statistics.median(vals) if vals else None


table = {}   # (arm, cls) -> {pp: [..], tg: [..]}
for c in cells:
    t = table.setdefault((c["arm"], c["cls"]), {"pp": [], "tg": []})
    if c.get("pp_tps"):
        t["pp"].append(c["pp_tps"])
    if c.get("tg_tps"):
        t["tg"].append(c["tg_tps"])

print(f"cells: {len(cells)}  loads: {len(loads)}")
bad = [c for c in cells
       if c.get("prompt_n") != 4096 or c.get("predicted_n") != 256]
print(f"cells with prompt_n!=4096 or predicted_n!=256: {len(bad)}")
for c in bad:
    print("  FLAG", c)

print("\n== medians (pp / tg tok/s) and stock spread ==")
summary = {}
for arm in ARMS:
    for cls in CLASSES:
        t = table.get((arm, cls))
        if not t:
            continue
        pp, tg = med(t["pp"]), med(t["tg"])
        summary[(arm, cls)] = (pp, tg)
        extra = ""
        if arm == "stock":
            for name, vals, m in (("pp", t["pp"], pp), ("tg", t["tg"], tg)):
                if vals and m:
                    spread = (max(vals) - min(vals)) / m
                    extra += f" {name}_spread={spread:.3f}"
        print(f"{arm:12s} {cls:7s} pp={pp and round(pp,1)} "
              f"tg={tg and round(tg,2)} n={len(t['pp'])}{extra}")

print("\n== grades vs stock (WIN >=+3%, LOSE <=-3%; NOISY if stock "
      "spread >6%) ==")


def grade(arm, cls, metric_idx, metric_name):
    s = summary.get(("stock", cls))
    a = summary.get((arm, cls))
    if not s or not a or not s[metric_idx] or not a[metric_idx]:
        return None
    t = table[("stock", cls)]
    vals = t["pp" if metric_idx == 0 else "tg"]
    spread = (max(vals) - min(vals)) / s[metric_idx] if vals else 0
    ratio = a[metric_idx] / s[metric_idx]
    if spread > 0.06:
        return ("NOISY", ratio, spread)
    if ratio >= 1.03:
        return ("WIN", ratio, spread)
    if ratio <= 0.97:
        return ("LOSE", ratio, spread)
    return ("TIE", ratio, spread)


grades = {}
for arm in ARMS[1:]:
    for cls in CLASSES:
        if (arm, cls) not in summary:
            continue
        for idx, name in ((0, "pp"), (1, "tg")):
            g = grade(arm, cls, idx, name)
            if g:
                grades[(arm, cls, name)] = g
                print(f"{arm:12s} {cls:7s} {name}: {g[0]:5s} "
                      f"ratio={g[1]:.4f} stock_spread={g[2]:.3f}")

print("\n== arm verdicts (pre-registered rules) ==")
for arm in ("pooled", "cache"):
    tg_wins = sum(1 for cls in CLASSES
                  if grades.get((arm, cls, "tg"), ("",))[0] == "WIN")
    pp_wins = sum(1 for cls in CLASSES
                  if grades.get((arm, cls, "pp"), ("",))[0] == "WIN")
    tg_loses = sum(1 for cls in CLASSES
                   if grades.get((arm, cls, "tg"), ("",))[0] == "LOSE")
    any_lose = sum(1 for cls in CLASSES for m in ("pp", "tg")
                   if grades.get((arm, cls, m), ("",))[0] == "LOSE")
    pp_loses = sum(1 for cls in CLASSES
                   if grades.get((arm, cls, "pp"), ("",))[0] == "LOSE")
    keep = (tg_wins >= 3 and any_lose == 0) or \
           (pp_wins >= 3 and tg_loses == 0)
    dead = tg_loses >= 2
    print(f"{arm}: tg WIN {tg_wins}/4, pp WIN {pp_wins}/4, "
          f"tg LOSE {tg_loses}, pp LOSE {pp_loses} -> "
          f"{'WORTH KEEPING' if keep else 'DEAD (decode)' if dead else 'TIE/mixed'}")
pc_wins = 0
for cls in CLASSES:
    arm = f"heat-{cls}"
    g_tg = grades.get((arm, cls, "tg"), ("",))[0]
    g_pp = grades.get((arm, cls, "pp"), ("",))[0]
    win = (g_tg == "WIN" and g_pp != "LOSE") or \
          (g_pp == "WIN" and g_tg != "LOSE")
    pc_wins += 1 if win else 0
    print(f"{arm} on {cls}: tg={g_tg} pp={g_pp} -> "
          f"{'WIN' if win else 'no win'}")
print(f"per-class arms winning their class: {pc_wins}/4 "
      f"(>=3 = per-class worth it)")

print("\n== loads (vram free after load, MiB) ==")
for ld in loads:
    print(f"r{ld['round']} {ld['arm']:12s} load={ld['load_wall_s']}s "
          f"vram_free={ld.get('vram_free_mib_after_load')}")
