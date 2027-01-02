# DRAFT — PR #16616 NT re-validation comment — do not post without Cory's approval

Thanks for the thank-you, and for the new tuning work. I re-ran validation on my retail RX 9070 XT against the current head (`efb03a14`) and its develop merge-base (`25644278`), same method as before: side prefixes, both libraries resident in one session, A/B/B/A, median timing, CPU-reference correctness checked on every call, `TENSILE_AUTO_GSU_ALGO=1` on both sides.

The latest works. All 22 new entries confirmed, correctness clean on every shape:

- BF16 NT long-K (9 shapes, K 16K–1M): geomean 1.97×, range 1.37–2.59×
- FP32 NT long-K (10 shapes): geomean 2.96×, range 2.16–3.93×
- FP32 NN prefill entry (16×1, K=3, batch 139776, measured as written): 4.21×
- BF16 TN prefill (4096×256×14336): 1.00× — kernel changed, timing neutral
- FP16 TN point (16×2, K=1048576): 34.9× — the base library's pick at that shape was clearly a bad fallback

Controls the PR shouldn't affect sat at 0.996–1.004×. Nothing was slower than baseline. One honesty note carried over from last time: my algo-struct hash differed between the two builds even on controls, so the timing and controls carry the argument, not kernel identity.

Happy to run anything else on this card if it's useful.

---
Run record: results at ~/rocm-pr16616-nt-validation-20261230/results-20261231-033417 on the PC (results.jsonl, SUMMARY.md, environment.txt). Harness extended from the Dec 19 packet with NT layout, FP32 datatype, and a strided-batch path for the one batched entry; every other condition identical. 25 shapes total (22 PR entries + 3 controls), 0 correctness flags, 0 shapes slower by >1%.
