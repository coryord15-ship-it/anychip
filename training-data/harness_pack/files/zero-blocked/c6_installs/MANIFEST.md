# Build C6 — installs/builds not present (frees 11 items)

**Zero-blocked build, Jan 1, 2027.** These 11 items each need a piece of
software that is not on the box. Under Cory's tool-shelf rule (scan / vet /
list, download only on his okay), the builds are delivered as
**vetted, scripted, and gated**: `install.sh` is dry-run by default and
executes only with `--go`. Staging the scripts + this manifest is the
build; running them is one command per item when the card is free and
Cory's download okay is on record. Nothing here was downloaded during
the zero-blocked build-out, and the ledger reclassification names this
staging as the run path — QUEUED, not blocked.

| Item | Missing piece | Build (script target) | Source / risk |
|---|---|---|---|
| 1704 | native FP8 attention kernel with arbitrary masks | `aiter` — build ROCm/aiter from source, probe for an FP8 attention entry point with mask support | github.com/ROCm/aiter; medium build (~30–60 min) |
| 1705 | native FP8 block-sparse attention kernel | same aiter build (block-sparse attention lives there); probe after 1704 | shared with 1704 |
| 1756 | native FP8 conv backend | MIOpen source build (FP8 conv is in MIOpen master, not the 7.2.4 package) or CK FP8 conv example build | github.com/ROCm/MIOpen; long build |
| 1795 | static-binary llama.cpp | house tree (~/wave4-llama) rebuilt with static linking | local source, no download |
| 1796 | debug-instrumented hipBLASLt | rocm-libraries hipBLASLt source build, debug + logging, separate prefix | github.com/ROCm/rocm-libraries (sparse checkout); long build |
| 1797 | device-side-assertions lane build | hipBLASLt (or lane harness lib) rebuilt with device asserts enabled, separate prefix | shared tree with 1796 |
| 1861 | same library, second instance | the 1796 build installed to a second prefix IS the second instance (different build of the same library) | no extra download |
| 1917 | profiler lane that names kernels | rocprofv3 check/install (rocprofiler-sdk ships with ROCm; verify presence first — may already be on the box) | package check first |
| 1746 | sanitizer-instrumented lane | lane harness rebuilt with ROCm AddressSanitizer (-fsanitize=address, xnack build) | compiler flags; known-finicky, result reported either way |
| 1757 | debug/sanitizer lane (second instance, different family leg) | same ASAN build as 1746 | shared with 1746 |
| 1580 | Unsloth-style fused FP8 training | pip install unsloth into a scratch venv (never the campaign venv), or torchao FP8-training fallback | PyPI download; Cory's okay required |

Build order inside C6: 1917 check (may already exist) → 1795 (local,
no download) → aiter (1704+1705) → hipBLASLt pair (1796+1797+1861) →
MIOpen (1756) → ASAN (1746+1757) → 1580.
