# Regression fixtures

These files are **fixture data**. They are not measurements from any
GPU, driver, or ROCm release.

- `stack-a.json` — labelled stand-in for a recorded run on stack A
  (fixture identity `fixture-rocm-a` / `7.2.4-fixture`).
- `stack-b.json` — labelled stand-in for a recorded run on stack B
  (fixture identity `fixture-rocm-b` / `future-fixture`).

Cell metrics in these files are round fixture numbers chosen so the
diff logic can be tested (slower, faster/fixed, changed verdict,
within noise). Do not cite them as AnyChip results.
