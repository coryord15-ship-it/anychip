# FP8-2000 MODEL family — session-8 fast cell (1 of 1 fast cells)

- #1456 embedding rows by frequency tier: with TRUE per-row scales, FP8 error is
  flat across tiers (top-100 0.0275, mid 0.0264, rare 0.0260). With scales
  ESTIMATED from usage-proportional samples, error grows steeply down the tiers
  (0.0380 / 0.0546 / 0.1159) — rare rows take 4.5× their true-scale error. The
  idea's mechanism is confirmed exactly: rare-token rows are not intrinsically
  fragile; their scale estimates are.
