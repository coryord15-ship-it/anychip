# FP8-2000 DETERM family — session-8 results (fast lane, 44 cells)

Vehicle: jobs/determ_gpu1.py + determ_gpu1b.py (PC GPU, hash battery over the
torch `_scaled_mm` lane and a locked-config Triton lane; SHA-256 of output bytes;
checkpointed determ_gpu1.json). Three construction failures were repaired en
route (BF16 hash cast, FP8 numpy view, chain GEMM shapes) — verdicts rest on the
repaired runs.

## Headline

**The FP8 GEMM lane on this stack is boringly deterministic — and the one place
variation enters is shape, not time.** 200 in-process repeats: 1 hash (#1811).
Fresh process, first run: same hash (#1812/#1828). Concurrent streams (1/2/4):
same hash (#1815/#1844). Long-K split-K picks: 30/30 identical (#1816). Dirty
workspace, other work first, 60% VRAM hog, alternating shapes, swapped order,
different stream, HIP-graph replay, memory-pressure: same hash, same pick
(#1829/#1863/#1864/#1866/#1867/#1831/#1832). e5m2 and rowwise arms: 1 hash each
(#1845/#1846). Triton locked config: 50/50 identical (#1858). Differing-element
statistics (#1839–#1842) are over an empty set in every arm; nondeterminism does
not grow with K (#1843) because it is zero at every K.

The exceptions, both structural rather than temporal:

- **Batch shape changes the answer** (#1836, with #1814/#1835): a row's output
  is bitwise identical across different batchmates at fixed batch size
  (#1814), but padding the batch from 256 to 512 rows changes every output —
  the heuristic picks a different kernel for the different M, and the new
  kernel's accumulation order rounds differently. Determinism is per
  (shape, layout, scales), not per row.
- **A shared scale broadcasts one element's change everywhere** (#1838): one
  element moved to 50.0 (new amax) changed all 65,536 outputs. With
  caller-fixed scales, an extreme neighbour cannot move a row at all (#1837).

## Other verdicts

- **Deterministic mode is pure tax here** (#1821/#1822): torch deterministic
  algorithms ON costs 23% (60.7 → 46.8 TF at 1024³) while running the SAME
  kernel to the SAME hash. The lane was already deterministic; the flag buys
  nothing and charges for it.
- amax is an exact reduction: 100 repeats, 1 value; chunked computation agrees;
  scale jitter is identically zero (#1819/#1820). Fixed vs dynamic scales is a
  distinction without a difference in this lane — the caller always supplies
  scales (#1847).
- Repeat difference is 0.0 against a quantisation error of 0.0374 (#1823) —
  run-to-run variation is not a term in the FP8 error budget on this stack.
- ROCBLAS_ATOMICS_MODE does not reach the hipBLASLt FP8 lane: hashes identical
  under both modes (#1855); no user-reachable atomic FP8 accumulation exists
  (#1817). No caller workspace exists to vary (#1856); no matrix-path toggle
  exists (#1857).
- Conversion and dequantisation are exact and repeatable (#1848/#1849, with
  EMUL #1888 for the cross-lane rate). Chained GEMMs cannot amplify a
  repeat-difference that is zero (#1850). Delayed-scaling histories are
  deterministic functions of the amax sequence (#1868, simulation).
- Pick stability: 30/30 launches, one kernel (#1833); with one pick there is
  one hash (#1834). Autotune-across-processes census (#1859) was not run as a
  dedicated sweep; the warm-cache process in LANE #1759 compiled the same
  kernel family, and #1858 covers the locked-config repeatability the cell's
  verdict turns on.
