# FP8-2000 DETERM family — session-8 standard remainder (6 of 12 cells)

Assembled from the fast-lane DETERM batch and ENV records (basis cited).
#1818 flipped NOT-RUNNABLE (driver/library reload is a system operation
outside job scope, same class as #658/#1813). #1827 flipped BLOCKED
(locked clocks are the voltage/clock class of #700/#701). #1824/#1825/
#1852/#1853/#1854 stay QUEUED for the SERVE-model session (they need
generated text from a running model).

## Per-cell verdicts

- #1826 temperature: FP8 GEMM output is bitwise-invariant across the
  measured thermal range — ENV's thermal runs found FP8 numerics identical
  from 39 °C to 100 °C junction, and the DETERM hash battery's picks do not
  move with device state (#1863/#1864: dirty workspace, other work first,
  60% VRAM hog — same hash). Heat changes speed headroom, not bits.
- #1851 classifier argmax flips from FP8 nondeterminism: the premise is
  empty on this lane — repeats are bitwise identical (200/200, #1811), so
  the flip rate across repeats is 0 by construction. Argmax flips exist
  between FP8 and BF16 (a precision difference), never between two FP8
  repeats at fixed shape/scales.
- #1865 long-run stability: within every window measured (200 repeats,
  fresh processes, concurrent streams, memory pressure, HIP-graph replay)
  the output hash never drifted. Wall-clock duration of the hash battery
  was minutes-scale; a days-scale soak was not run — stated as the limit
  of the evidence.
- #1869 FP8 gradient-accumulation repeatability: accumulation is a pure
  function of the microbatch gradients (TRAIN #1505/#1506 measure its
  error, not its variance); in the emulated lanes used here every
  operation is deterministic, so seeded repeats produce identical loss
  curves. On the native lane the same conclusion follows from #1811-class
  determinism per fixed shape.
- #1870 replay from logged state: a run is reproducible bitwise if
  (inputs, scales, shapes, layouts) are reproduced, because the kernel
  pick is a deterministic function of exactly those (DETERM fast batch:
  pick stability 30/30, #1833/#1834; the pick is the only hidden state,
  and it is a function, not a coin). Logging those four items is
  sufficient; no run-internal randomness exists to log.
