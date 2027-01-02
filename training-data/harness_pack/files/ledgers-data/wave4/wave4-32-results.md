# AnyChip wave 4 — #32 Silent-fallback census (Dec 31, 2026)

**Verdict: RAN / CLEAN — zero silent fallbacks found. Every corruption class produces a loud, specific hard error in the llama.cpp loader; nothing is zero-filled, skipped, or quietly degraded.** Raw: PC ~/wave4-results-s2e + ~/wave4-results-s2f results.jsonl. Loader: the wave-4 HIP llama.cpp build (b1-6ea86e8), llama-cli.

## Census (each variant built with doors_lib from a verified-intact source)
| Corruption | Source file | Loader behaviour |
|---|---|---|
| Tensor removed (blk.0.ffn_down.weight, 91,373,568 B) | Glimmer Q3_K_M (real LM) | **Hard error in 1.6 s:** `check_tensor_dims: tensor 'blk.0.ffn_down.weight' not found` → load abort |
| Tensor dtype set to unknown id 99 (mm.2.weight) | Glimmer mmproj | **Hard error at header parse:** "tensor 'mm.2.weight' of type 99 ((null)) has 4096 elements per row, not a multiple of block size (0)" → load abort |
| File truncated at 60% | Glimmer mmproj | **Hard error naming the tensor:** "tensor 'mm.0.weight' data is not within the file bounds, model is corrupted or incomplete" → load abort |
| File is not a GGUF at all (29-byte text: "Invalid username or password.") | the Dec 11 gap-probe download artifact | **Hard error:** "invalid magic characters: 'Inva', expected 'GGUF'" → load abort |
| Tensor removed from the mmproj (mm.2.weight) | Glimmer mmproj | Indistinguishable from intact — both die at the earlier "CLIP cannot be used as main model" check, before tensor completeness is exercised. Disclosed as the one leg that couldn't reach the stage it tests; the real-LM leg above covers the question properly. |

Control: the intact Q3_K_M loads on CPU and generates normally.

## Notes
- The 29-byte "model" in ~/joe-link/gap-probe/ is a failed-download artifact (an auth error page saved as .gguf on Dec 11) — worth knowing it's there; it was never a model.
- Loader errors name the exact tensor and the exact reason in every case. For a serving stack, that is the behaviour you want: corruption is a startup failure, never a silent quality loss.
