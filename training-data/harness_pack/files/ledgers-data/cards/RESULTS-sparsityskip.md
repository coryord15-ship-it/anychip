# AnyChip card 15 — skipping 2:4 sparsity kernel (Dec 26, 2026)

Job `20261226-0912xx-anychip-sparsity-skip-24`, exit 0, RX 9070 XT.
Raw: `results-sparsityskip.json`.

## Verdict vs the pre-registered bar — NOT CLEARED (the expected "no")

Bar: ≥1.5× dense fp32 at the batch A shape (1024×4096×8), carrying
the measured 2:4 error. Measured:

| shape | dense fp32 | skip 2:4 | speedup |
|---|---|---|---|
| **1024×4096 (batch A)** | 91.8 | 47.5 | **0.52×** |
| 512×8192 | 104.4 | 45.8 | 0.44× |
| 2048×2048 | 91.2 | 73.4 | 0.80× |
| 256×16384 | 97.1 | 46.1 | 0.48× |
| 4096×1024 | 70.7 | 143.2 | 2.03× |

The kernel is correct — single-row dot vs the fp64 anchor over the
masked values: rel err 5.2e-07; in-session masked error 0.364
(card 7 measured 0.355). It is simply slower than dense at every
serving-shaped geometry. Halving the FMAs and the A-stream traffic
does not pay, because the cost moves to the B side: dense streams B
sequentially, the skipping kernel gathers B at scattered offsets
per kept element, and the gather + index decode eats the savings.

The one win is real and worth recording: at 4096×1024 — many rows,
short rows, B small enough to stay hot — skipping pays 2.03×. The
niche exists, but it is the opposite of the GEMV/serving shape this
lane cares about.

**The sparsity question closes for the Vulkan lane**, on numbers:
masked = dense (card 7), skipping < dense at the shapes that matter
(this card), and fp8_e4m3 dense runs 116 Gelem/s at 0.029 error
(card 12) — dominating 2:4 sparsity on speed AND accuracy at once.
No sparsity claim survives; winners.json's rule stands proven from
both sides.

NOT CHECKED: 1:4 sparsity (worse error, same gather problem);
block-sparse (coarse blocks would restore B locality — a different
format, not this question); sparsity on the CPU lane.
