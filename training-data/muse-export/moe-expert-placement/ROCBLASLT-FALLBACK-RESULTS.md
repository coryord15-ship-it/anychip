# rocBLASLt Fallback Hunt — Results

**Date:** Nov 28, 2026, ~11:16–11:30 PM EST
**Order (Cory):** chase the ROCm GEMM fallback — find why
rocBLASLt is crippled on this card.
**Symptom on record:** LM Studio's ROCm vendor llama-server
logs

```
rocblaslt error: Cannot read "TensileLibrary_lazy_gfx1201.dat"
rocblaslt error: Could not load "TensileLibrary_lazy_gfx1201.dat"
```

and tonight's Q3 ROCm battery measured 51.08 / 51.45 tok/s
where the Vulkan bench of the same file hit 200.63.

## Verdict (two findings, and they point in opposite directions)

1. **The error is real and the packaging gap is proven.**
   LM Studio's vendor package ships `libhipblaslt.dll` but
   **no `hipblaslt/library` directory at all** — hipBLASLt
   has zero Tensile solutions available to it on this
   machine, and no environment variable redirects it.
2. **The error is NOT what capped decode at ~51 tok/s.**
   In a controlled rerun of the *identical* server and
   config on a clean machine, the ROCm server decoded at
   **~143 tok/s with the same error lines in its log**,
   and prefilled at **~3,992 tok/s**. The 51 readings came
   from a run whose own counters document a memory-starved
   machine (RAM free 0.2 GB, shared GPU memory 13,538 MB;
   the clean rerun shows 180 MB shared). There is no
   ~51 tok/s ROCm ceiling for this config. The premise
   that the Tensile fallback caps the server does not
   survive the controlled test.

**No fix was applied** — deliberately. The step-3 proof
failed in both directions: the only gfx1201 hipBLASLt
data on this machine is ROCm 10.3-format, and the vendor
DLL provably cannot load it (below); and speed is
unlinked to the error anyway. Adding those files to the
vendor bin would have changed nothing. The real fix is a
packaging fix for LM Studio/AMD (ship a `hipblaslt/
library` built for the DLL's own ROCm generation),
recorded here as a proposal, not performed.

## 1. Research (done first, per the research-before-probing law)

How hipBLASLt finds `TensileLibrary_lazy_<arch>.dat`:

- The error text lives in hipBLASLt's internal
  `amd_detail/rocblaslt` Tensile host code; its own
  message for a bad path is *"Make sure that
  HIPBLASLT_TENSILE_LIBPATH is set correctly."*
  (ROCm/hipBLASLt commit e1789fb,
  https://github.com/ROCm/hipBLASLt/commit/e1789fb9b1358a42524c27c2b9887d1b2915c2fc)
- AMD's hipBLASLt install doc: the library carries a
  runtime dependency on the entire `hipblaslt/`
  subdirectory; *"You can move this folder, but you must
  set the environment variable HIPBLASLT_TENSILE_LIBPATH
  to the new location."*
  (https://rocmdocs.amd.com/projects/hipBLASLt/en/latest/install/building-installing-hipblaslt.html)
- Same pattern for rocBLAS, per AMD's Windows install
  guide: the `rocblas/` subdirectory *"must be kept in
  the same directory as the rocblas.dll"* or
  `ROCBLAS_TENSILE_LIBPATH` must point at it.
  (https://rocm.docs.amd.com/projects/rocBLAS/en/docs-6.0.0/Windows_Install_Guide.html)
- Default resolution is therefore: env var if set, else
  `<dir of the DLL>\hipblaslt\library\` (mirrored for
  rocBLAS). Community troubleshooting for Windows ROCm
  bundles says the same and prescribes setting both
  `ROCBLAS_TENSILE_LIBPATH=<HIP_ROOT>\bin\rocblas\library`
  and `HIPBLASLT_TENSILE_LIBPATH=<HIP_ROOT>\bin\hipblaslt\library`.
  (https://github.com/speedstu/cuda-for-amd-windows/blob/HEAD/docs/TROUBLESHOOTING.md)
- The exact failure is a known RDNA4 pattern. Ollama
  issue #12908 (RX 9070 XT): `Cannot read
  .../hipblaslt/library/TensileLibrary_lazy_gfx1201.dat`
  while the file existed only under `rocblas/library/`
  — a packaging omission of the hipblaslt tree.
  (https://github.com/ollama/ollama/issues/12908)
- Unsloth PR #5301 documents the same class of bug in
  llama.cpp Windows prebuilts: the bundle *"bundles its
  own rocblas.dll next to the binary but not the Tensile
  kernel library files it depends on at runtime"*; their
  fix is `ROCBLAS_TENSILE_LIBPATH=<HIP_PATH>\bin\rocblas\library`.
  (https://github.com/unslothai/unsloth/pull/5301)
- TheRock layout wrinkle (FAISS CI commit): in TheRock
  builds the hipBLASLt lazy index *"sits in a per-arch
  subdirectory"* of `lib/hipblaslt/library/` and stock
  hipBLASLt *"does not find the Tensile lazy-load index
  in that layout"*; workaround is
  `HIPBLASLT_TENSILE_LIBPATH=<...>/library/<arch>`.
  (https://github.com/facebookresearch/faiss/commit/6a05fb92cdf6f542adc2bfd810139c9fd4de9691)
  A Windows torch-ROCm guide (SAM 3 on Ryzen AI) found
  the same genus: files present on disk but isolated in
  a folder the loader never looks in.
  (https://dev.to/sns_ar/running-sam-3-on-amd-ryzen-ai-max-395-a-complete-guide-to-fixing-the-rocblas-error-25io)
- Why it matters when it does bite: rocBLAS design
  notes list **gfx1201 as defaulting to hipBLASLt for
  all data types**, falling back to Tensile only where
  hipBLASLt has no solution or errors.
  (https://rocm.docs.amd.com/projects/rocBLAS/en/docs-10.2.0/conceptual/rocblas-design-notes.html)

## 2. Forensics (PC, read-only)

**LM Studio vendor bin** — `~\.lmstudio\
extensions\backends\vendor\win-llama-rocm-vendor-v6\bin\`:

| Entry | Size |
|---|---|
| amd_comgr_3.dll | 115,274,648 B |
| amdhip64_7.dll | 18,176,408 B |
| libhipblas.dll | 716,696 B |
| **libhipblaslt.dll** | **6,012,312 B** |
| rocblas.dll | 41,072,536 B |
| `rocblas\` | subdir, **881 TensileLibrary\* files** |

- `rocblas\library\TensileLibrary_lazy_gfx1201.dat`
  **exists** in the vendor package (alongside gfx906,
  1030, 1100, 1101, 1102, 1150, 1151, 1200 lazy files).
  rocBLAS's own house is in order — consistent with the
  error prefix being `rocblaslt` (hipBLASLt's internal
  namespace), not `rocBLAS`.
- **There is no `hipblaslt\` subdirectory anywhere in
  the vendor package.** Zero hipBLASLt Tensile files.
- The backend dir (llama-server.exe's home) contains no
  Tensile files at all; the BLAS DLLs load from the
  vendor bin via PATH.
- Environment: `HIP_PATH`, `ROCM_PATH`,
  `ROCBLAS_TENSILE_LIBPATH`, `HIPBLASLT_TENSILE_LIBPATH`
  are **all unset** (Machine and User). No
  `C:\Program Files\AMD\ROCm` install exists.

**Torch venv** — `D:\YourProject\gpu-driver-research\
windows\venv-rocm10` (ROCm 10.3.0a20261123, torch
2.16.0a0+rocm10.3; this is the stack that hits 138 TF
FP16 GEMM on this card). In
`Lib\site-packages\_rocm_sdk_libraries\bin\`:

| Entry | Size |
|---|---|
| hipblas.dll | 809,472 B |
| libhipblaslt.dll | 2,999,808 B |
| rocblas.dll | 21,483,520 B |

- `rocblas\library\`: 110 files, 10,133,706 B, incl.
  `TensileLibrary_lazy_gfx1201.dat` (18,085 B) and
  per-type `*_fallback_gfx1201` .dat/.hsaco files.
- `hipblaslt\library\`: **0 files at top level**, one
  subdir `gfx1201\` holding **292 files /
  169,963,221 B** (.co + .dat.zlib pairs), incl.
  **`TensileLibrary_lazy_gfx1201.dat.zlib` (2,695 B)**.
  There is **no plain `.dat`** anywhere in the
  hipBLASLt tree — TheRock ships the lazy index (and
  every per-solution logic file) zlib-compressed, in a
  per-arch subdirectory.

So: working gfx1201 hipBLASLt data exists on exactly
one place on this machine, in a layout (per-arch
subdir) and format (.dat.zlib) that differ from what
the vendor DLL asks for (`TensileLibrary_lazy_
gfx1201.dat`, plain, in `hipblaslt\library`).

## 3. Controlled tests (env var only; nothing on disk changed)

Vendor llama-server, Q3 file, `-ngl 99 -fa 1 -ctk q8_0
-ctv q8_0 -c 16384 -t 12 -np 1`, battery (code/math/
story/chat, temp 0, 300 tok) timed by server timings,
2 passes. LM Studio verified empty before every run.

| Config | HIPBLASLT_TENSILE_LIBPATH | Decode p1 / p2 (tok/s) | Tensile error? |
|---|---|---|---|
| A baseline | (unset) | **143.13 / 143.89** | YES |
| B | venv `...\hipblaslt\library\gfx1201` | 143.24 / 141.55 | YES |
| C | venv `...\hipblaslt\library` | 142.99 / 143.40 | YES |
| D | staging copy, lazy index decompressed to plain .dat | 139.46 / 140.30 | partial |
| F baseline + prefill | (unset) | 141.78–143.38 | YES |
| E | staging copy, **all 146** .dat.zlib decompressed | 143.66 | partial |

What the log lines prove, config by config:

- **B:** the loader honored the env var and looked at
  exactly `...\library\gfx1201\TensileLibrary_lazy_
  gfx1201.dat` — and failed, because that tree holds
  only the `.dat.zlib` name. The loader wants the
  plain `.dat`.
- **C:** pointed at `library\`, the loader appended
  `\gfx1201\` itself and failed the same way. Path
  resolution is not the problem; the file's name/format
  is.
- **D:** with a plain `.dat` present (decompressed lazy
  index, 122,023 B), *"Cannot read" disappeared* — the
  DLL read the file — but *"Could not load" remained*.
- **E:** with **every** per-solution `.dat.zlib` also
  decompressed to plain `.dat` beside it, *"Could not
  load" still remained*. This rules out the
  missing-sibling explanation: the ROCm 10.3 lazy
  library's serialization is itself rejected by the
  vendor DLL (a ROCm 7.x-generation tensilelite
  reader). Cross-generation data is not a fix.
- **F (the decisive one):** baseline, no redirection —
  decode 141.78 (warm) / 143.38, **prefill 3,652
  tokens at 3,991.9 tok/s** (vs the Vulkan bench's
  pp4096 of 2,830.81), GPU dedicated 15,279 MB /
  **shared 180 MB**, RAM free 12.1 GB during the run.
  Full speed, both phases, error lines present.

## 4. Root cause

**The error:** LM Studio's ROCm vendor package
(`win-llama-rocm-vendor-v6`) is packaged without the
`hipblaslt/library` tree its own `libhipblaslt.dll`
requires — the same omission class as Ollama #12908
and the Unsloth-documented llama.cpp prebuilt gap.
With no env override set, hipBLASLt initializes with
no Tensile solutions and logs the two error lines on
every run. ggml's HIP backend absorbs the failure
(it has its own quantized-GEMM kernels, and rocBLAS —
whose files *are* present — still works), which is
why the failure is silent in the speed numbers.

**The ~51 tok/s reading:** not a ceiling and not the
Tensile fallback. Tonight's 51.08 / 51.45 ROCm battery
ran while the machine was memory-starved — the Q3
report's own counters show RAM free falling to
**0.2 GB** and shared GPU memory at **13,538 MB**
during that run, versus **180 MB shared** in the clean
rerun. Under that pressure the model was effectively
being served through system memory. The Q4 split
numbers from the same evening (~43 at ngl 34, ~51–55
at ngl 42) are separately explained: the settings diff
replicated them on the standalone engine at identical
settings — that is CPU-split cost, not a ROCm defect.

**Residual gap, stated honestly:** the ROCm server's
~143 (server-timed battery) vs the Vulkan bench's
200.63 (llama-bench tg128) is not an apples-to-apples
comparison — different harness, different prompt mix —
and independent reporting does document immature
gfx1201 ROCm GEMM performance vs Vulkan in other
workloads (PrismML llama.cpp issue #49,
https://github.com/prismml-eng/llama.cpp/issues/49).
Nothing measured tonight attributes any of that gap
to the missing Tensile file.

## 5. Fix status

- **Applied: none.** Per the order, file additions
  required step-3 proof; step 3 proved the available
  data unloadable by this DLL and the speed unlinked
  to the error. Vendor bin verified byte-for-byte the
  same inventory after the tests (881 TensileLibrary*
  files, still no `hipblaslt` dir).
- **Proposal (for Cory / a future LM Studio or AMD
  report):** the vendor package should ship
  `bin\hipblaslt\library\` with the gfx1201 (and
  sibling-arch) Tensile files built for the same ROCm
  generation as its `libhipblaslt.dll` — or LM Studio
  should set `HIPBLASLT_TENSILE_LIBPATH` when spawning
  the engine, as Unsloth's fix does for rocBLAS. Until
  then hipBLASLt runs empty on every LM Studio ROCm
  install of this package; on this workload that costs
  nothing measurable, but any workload that truly
  routes through hipBLASLt heuristics would silently
  take the fallback.
- The two staging dirs created for runs D/E under
  `D:\YourProject\moe-arm2\` were removed after the
  tests; they are recreatable in seconds from the
  venv tree (copy `hipblaslt\library\gfx1201`, zlib-
  decompress the `.dat.zlib` files).

## 6. Housekeeping

- LM Studio verified empty before every load; the
  Q4_K_M was never loaded in this hunt (Q3 at -ngl 99
  only, as ordered).
- All server trees killed; final check: no llama
  processes, LM Studio running with no models loaded,
  RAM free 25.6 GB, vendor bin unchanged.
- Jobs: `20261128-231632-rocblaslt-forensics`,
  `20261128-231741-rocblaslt-forensics2`,
  `20261128-231846-rocblaslt-forensics3`,
  `20261128-232004-rocblaslt-envtest`,
  `20261128-232459-rocblaslt-envtest2`,
  `20261128-232846-rocblaslt-finalcheck`
  ("failed" labels are the known Joe Link v1.0
  meta-save bug; all outputs complete).

## Addendum (Nov 29, 2026) — citation retracted

The GitHub issue sweep (GITHUB-ISSUE-SWEEP-20261129.md) found that **PrismML #49, cited in this report as corroboration for ROCm trailing Vulkan, was retracted by its own author** — on retest, mainline HIP beat Vulkan on his rig and his fork's stale base was the bug. Do not cite PrismML #49 again. The matched result in this report stands on its own measurements (and is independently consistent with lmstudio #574's ~0.84x and a Strix Halo repo's ~37%).
