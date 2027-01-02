# Joe's scripts: training-data inventory

Built Jan 1, 2027 from Grok_harness_pack.zip and All_remaining_scripts.zip. No script was run. Paths below are relative to this folder.

## Counts

- Source files: 4,506 (harness_pack 250, remaining 4,256), 57,002,844 bytes unpacked. Plus this inventory, inventory.csv and REDACTIONS.md.
- Scripts (py, cpp, c, sh, comp, glsl, h, js, ps1, bat, cu, spvasm): 4410. Distinct contents among them: 3390.
- Other files: 84 .md (ledgers and results), 8 .spv, 2 .spvasm counted as scripts, 2 .bin, 2 .txt.
- Duplicates: 151 of the 250 harness_pack files are byte-identical to a file in remaining/. contribution-scout-20261227/repo-copy and goals/ duplicate each other and joe-link heavily. inventory.csv column duplicate_of names the first identical copy.
- Purpose source: docstring 1023, header comment 1081, later comment 849, unclear 1457. Unclear means the file has no docstring or comment; the purpose was not guessed.

## Programs

Devices and libraries are counted by keyword mention in each script (or its path), so they show what a script mentions, not a verified target. Counts in parentheses are scripts.

| Program | Scripts | Distinct | Devices mentioned | Libraries mentioned | Engine coverage | Lane |
| --- | --- | --- | --- | --- | --- | --- |
| RX 5700 XT ROCm project (gfx1010 builds/stages) | 821 | 456 | RX 5700 XT (gfx1010) (821), RX 9070 XT (gfx1201) (563), CPU 9900X3D (257), iGPU (gfx1036) (189) | llama.cpp/ggml (574), Vulkan (515), rocBLAS (445), HIP kernel (333), LM Studio (278), torch (223) | not covered | Library and model lane (builds) + Multi-device lane (gfx1010 built path via user BLAS prefix) |
| Upstream repros / contribution scout | 548 | 538 | RX 5700 XT (gfx1010) (421), RX 9070 XT (gfx1201) (278), CPU 9900X3D (143), iGPU (gfx1036) (87) | llama.cpp/ggml (345), Vulkan (260), rocBLAS (243), HIP kernel (231), torch (153), LM Studio (111) | not covered | Upstream repro lane |
| Equipment optimization program (builds) | 541 | 539 | RX 9070 XT (gfx1201) (201), RX 5700 XT (gfx1010) (187), CPU 9900X3D (70), iGPU (gfx1036) (47) | llama.cpp/ggml (111), HIP kernel (87), hipBLASLt (67), MIGraphX (58), Vulkan (45), rocBLAS (39) | not covered | Library and model lane (builds) |
| FP8 2,000-ideas campaign | 287 | 286 | CPU 9900X3D (40), RX 9070 XT (gfx1201) (25), iGPU (gfx1036) (8), RX 5700 XT (gfx1010) (1) | numpy (149), torch (81), llama.cpp/ggml (50), Triton (27), hipBLASLt (26), Vulkan (19) | partially | Questions lane: the 2,000-question catalog is committed, but soak queues campaign/fp8-2000 as needs-executor and only some question tags have executors |
| Local-model experiments (llama.cpp / LM Studio / Unsloth / QTIP) | 243 | 243 | RX 9070 XT (gfx1201) (18), CPU 9900X3D (10), RX 5700 XT (gfx1010) (6), iGPU (gfx1036) (3) | llama.cpp/ggml (176), LM Studio (122), Vulkan (86), HIP kernel (11), hipBLASLt (7), rocBLAS (6) | not covered | Library and model lane (model-level plugins, ggml/llama.cpp backend) |
| AMD tools polish / hipBLASLt kernel pick / 9070 XT discovery | 205 | 205 | RX 9070 XT (gfx1201) (112), CPU 9900X3D (82), RX 5700 XT (gfx1010) (54), iGPU (gfx1036) (37) | llama.cpp/ggml (113), rocBLAS (55), numpy (47), LM Studio (29), hipBLASLt (22), hipBLAS (8) | not covered | BLAS pick lane |
| Vulkan batches / Vulkan lane | 151 | 84 | RX 9070 XT (gfx1201) (67), RX 5700 XT (gfx1010) (49), CPU 9900X3D (18), iGPU (gfx1036) (17) | Vulkan (118), llama.cpp/ggml (66), numpy (44), LM Studio (23), rocBLAS (9), torch (3) | not covered | Other backends: Vulkan/RADV lane |
| hipBLASLt gfx1010 Tensile tuning | 138 | 138 | RX 5700 XT (gfx1010) (138), RX 9070 XT (gfx1201) (3), CPU 9900X3D (1) | hipBLASLt (119), rocBLAS (25), HIP kernel (18), hipBLAS (4), llama.cpp/ggml (3), Vulkan (1) | not covered | Library and model lane (builds) for gfx1010 |
| All-format battery (sessions 1-5) | 114 | 114 | RX 9070 XT (gfx1201) (38), CPU 9900X3D (25), RX 5700 XT (gfx1010) (16), iGPU (gfx1036) (6) | Vulkan (45), llama.cpp/ggml (36), torch (31), numpy (29), HIP kernel (14), rocBLAS (4) | partially | Census lane covers the session-1 torch census cells only; Vulkan, 5700 XT emulation, exposure and power legs are not covered |
| ROCm hunt program (five lanes) | 108 | 108 | RX 9070 XT (gfx1201) (60), RX 5700 XT (gfx1010) (38), CPU 9900X3D (23), iGPU (gfx1036) (19) | numpy (40), HIP kernel (36), rocBLAS (34), hipBLASLt (24), llama.cpp/ggml (15), hipBLAS (10) | not covered | Library and model lane + Accuracy lane |
| Joe Link misc | 108 | 107 | CPU 9900X3D (36), RX 9070 XT (gfx1201) (20), iGPU (gfx1036) (17), RX 5700 XT (gfx1010) (13) | Vulkan (31), LM Studio (29), llama.cpp/ggml (27), torch (22), numpy (14), rocBLAS (10) | unclear | mixed; review per script |
| Why-phase hunts (inside FP8 2,000-ideas jobs) | 103 | 103 | RX 9070 XT (gfx1201) (35), CPU 9900X3D (10), RX 5700 XT (gfx1010) (3), iGPU (gfx1036) (2) | HIP kernel (25), hipBLASLt (18), torch (16), numpy (13), hipBLAS (10), llama.cpp/ggml (6) | not covered | Why-phase lane |
| FP8 hammer | 87 | 44 | RX 9070 XT (gfx1201) (7), CPU 9900X3D (4) | Vulkan (8), hipBLASLt (7), HIP kernel (6), torch (4), hipBLAS (1) | not covered | FP8 hammer lane (raw hipBLASLt direct); campaigns/fp8-hammer is queued in soak as needs-executor |
| ROCm for the iGPU and CPU | 83 | 83 | iGPU (gfx1036) (83), CPU 9900X3D (83), RX 9070 XT (gfx1201) (14), RX 5700 XT (gfx1010) (9) | llama.cpp/ggml (57), LM Studio (36), rocBLAS (31), HIP kernel (4), Vulkan (3), torch (2) | not covered | Multi-device lane (iGPU, CPU) |
| gfx1310 rocBLAS reference enablement | 77 | 77 | RX 9070 XT (gfx1201) (12), CPU 9900X3D (1) | rocBLAS (49), llama.cpp/ggml (2), HIP kernel (1) | not covered | Library and model lane (builds, upstream) |
| Wave 4 | 76 | 76 | RX 9070 XT (gfx1201) (10), RX 5700 XT (gfx1010) (6), CPU 9900X3D (5), iGPU (gfx1036) (2) | llama.cpp/ggml (49), numpy (18), hipBLASLt (10), Vulkan (10), HIP kernel (7), torch (6) | not covered | BLAS pick lane + Library and model lane (llama.cpp builds/benches) |
| HIP kernel for house formats | 76 | 76 | RX 5700 XT (gfx1010) (47), RX 9070 XT (gfx1201) (13), CPU 9900X3D (9), iGPU (gfx1036) (2) | llama.cpp/ggml (48), HIP kernel (39), rocBLAS (27), hipBLAS (15), numpy (13), torch (7) | not covered | HIP intrinsic lane + Emulation lane |
| PC maintenance / inventory / system checks | 67 | 67 | RX 9070 XT (gfx1201) (6), iGPU (gfx1036) (4), RX 5700 XT (gfx1010) (4), CPU 9900X3D (3) | LM Studio (6), llama.cpp/ggml (5), Vulkan (2), torch (2), rocBLAS (1) | not covered | not a measurement lane (maintenance) |
| Blender / rendering / video | 56 | 56 | RX 5700 XT (gfx1010) (16), CPU 9900X3D (16), iGPU (gfx1036) (15), RX 9070 XT (gfx1201) (6) | torch (17), LM Studio (16), Blender (8), numpy (8), HIP kernel (8), Vulkan (6) | not covered | out of scope for the compute back end unless Cory wants a Blender lane; record as not-applicable-with-reason otherwise |
| Quantizer doors / Glimmer | 55 | 55 | CPU 9900X3D (8) | llama.cpp/ggml (39), numpy (17), Vulkan (15), torch (6), LM Studio (1) | not covered | Accuracy lane (real-tensor / model grading) |
| 9070 XT platform headroom survey | 54 | 54 | RX 9070 XT (gfx1201) (54), CPU 9900X3D (9), RX 5700 XT (gfx1010) (6), iGPU (gfx1036) (5) | hipBLASLt (27), HIP kernel (19), llama.cpp/ggml (16), torch (13), hipBLAS (10), LM Studio (5) | not covered | HIP intrinsic lane + BLAS pick lane |
| Joe Link agent (remote job runner) | 52 | 43 | CPU 9900X3D (6), iGPU (gfx1036) (1) | LM Studio (13), llama.cpp/ggml (3), hipBLAS (2) | not covered | not a measurement lane (transport); Phase 14 driver could reuse it |
| Kernel / BLAS / format probes (joe-link) | 50 | 50 | RX 5700 XT (gfx1010) (28), CPU 9900X3D (26), RX 9070 XT (gfx1201) (23), iGPU (gfx1036) (20) | LM Studio (37), torch (32), llama.cpp/ggml (25), rocBLAS (23), numpy (19), hipBLASLt (13) | not covered | HIP intrinsic / BLAS pick / Multi-device lanes |
| Zero-blocked unblocking harnesses (C1-C8) | 49 | 25 | CPU 9900X3D (10), iGPU (gfx1036) (9), RX 5700 XT (gfx1010) (2), RX 9070 XT (gfx1201) (2) | Vulkan (18), llama.cpp/ggml (14), torch (12), numpy (8), hipBLASLt (5), MIGraphX (4) | not covered | Emulation lane (codecs) + Other backends (Vulkan FP8) + iGPU lane |
| Memory / system (X3D placement, pstate, resident split, Infinity Cache) | 47 | 33 | CPU 9900X3D (27), RX 9070 XT (gfx1201) (26), RX 5700 XT (gfx1010) (21), iGPU (gfx1036) (14) | Vulkan (23), numpy (20), LM Studio (7), llama.cpp/ggml (6), torch (5), hipBLASLt (1) | not covered | Memory and system lane (power/clock sampling exists in live_battery/sampler.py, the probes themselves do not) |
| Loose scripts (remaining/ root) | 33 | 33 | RX 5700 XT (gfx1010) (4), RX 9070 XT (gfx1201) (3), CPU 9900X3D (2) | llama.cpp/ggml (4), torch (1), Blender (1), numpy (1), LM Studio (1), Vulkan (1) | unclear | mixed; review per script |
| Cards series (hot-expert, sim extension, asset grade) | 32 | 32 | CPU 9900X3D (15), RX 9070 XT (gfx1201) (7), RX 5700 XT (gfx1010) (4) | llama.cpp/ggml (18), Vulkan (14), numpy (5), hipBLASLt (2), LM Studio (2), rocBLAS (1) | not covered | Library and model lane / Accuracy lane |
| AnyChip engine runs on the PC (Joe's job-ac-*) | 30 | 30 | RX 9070 XT (gfx1201) (4), RX 5700 XT (gfx1010) (1), iGPU (gfx1036) (1), CPU 9900X3D (1) | Vulkan (2), hipBLASLt (1), rocBLAS (1), HIP kernel (1), torch (1) | already covered | not a new lane: these are Joe's runs of the engine itself |
| Non-compute goals (money, cleanup, art, editor) | 23 | 23 | none stated | llama.cpp/ggml (1), LM Studio (1) | not covered | not a measurement lane |
| Non-compute: mailbox / restore | 15 | 15 | RX 5700 XT (gfx1010) (1), CPU 9900X3D (1) | llama.cpp/ggml (7), Blender (4), hipBLASLt (3), Vulkan (1) | not covered | not a measurement lane |
| Shared GPU queue via Dropbox | 13 | 13 | none stated | none found | not covered | not a measurement lane (queue transport) |
| BLAS pick (top5pick) | 12 | 6 | RX 9070 XT (gfx1201) (4), CPU 9900X3D (2) | hipBLASLt (6), HIP kernel (4), Vulkan (2), hipBLAS (2) | not covered | BLAS pick lane |
| WMMA/SWMMAC ISA probes | 10 | 5 | RX 9070 XT (gfx1201) (10) | HIP kernel (10) | not covered | HIP intrinsic lane |
| Stage 6 (loose scripts) | 10 | 10 | RX 5700 XT (gfx1010) (5) | hipBLASLt (8), rocBLAS (2), llama.cpp/ggml (1) | unclear | review per script |
| Cards series (probe queue, Dec 26) | 10 | 10 | CPU 9900X3D (2) | numpy (2), Vulkan (1) | not covered | Memory and system lane |
| Census and layouts (battery torch lane) | 9 | 5 | RX 9070 XT (gfx1201) (9), CPU 9900X3D (3) | torch (8), Vulkan (1), llama.cpp/ggml (1), HIP kernel (1), numpy (1) | partially | Census lane: pinned census exists, but the 4096 census layout label and the fp8/int8/NT methods differ (see method findings) |
| GitHub / packaging helpers | 8 | 8 | RX 9070 XT (gfx1201) (1), iGPU (gfx1036) (1), CPU 9900X3D (1) | Vulkan (2), llama.cpp/ggml (1) | not covered | not a measurement lane |
| GitHub bot scan | 6 | 6 | RX 9070 XT (gfx1201) (5), CPU 9900X3D (2) | torch (4), HIP kernel (2), numpy (1), Triton (1), llama.cpp/ggml (1) | not covered | not a measurement lane |
| Non-compute: email cleanup | 2 | 2 | none stated | none found | not covered | not a measurement lane |
| AnyChip harvest | 1 | 1 | RX 9070 XT (gfx1201) (1), RX 5700 XT (gfx1010) (1) | hipBLASLt (1), rocBLAS (1), Triton (1), llama.cpp/ggml (1), HIP kernel (1), MIGraphX (1) | not covered | not a measurement lane (repo harvest) |

Programs named in the request that are not separate folders here:
- Waves 2 and 3: only logs/results (harness_pack/files/ledgers-data/WAVE2-LOG.md, blas-pick/wave3-probes-results.md). No wave-2/3 scripts found as a folder.
- Wave 5 (#51-#66): never ran; FP8 hammer family f8 is named wave5 flavors (f8-wave5-flavors-results.md).
- Board prospector / format search: the search harness itself is not in either zip. remaining/check.js (154,866 bytes) is the board viewer page with the results embedded (distilgpt2 25-matrix panel, line 158; 192 candidates x 80 generations, line 251). roundtrip-test.js sits beside it; its purpose is listed in inventory.csv.
- Bench series into the 260s, Linux opt builds: spread across goals/ and joe-link; not separated by folder name.

## Engine coverage basis

Read at repo main f7d27d3. live_battery runs torch GEMM cells (census, pinned census) and soak plans the processor x format x input-set x backend grid, but live_battery/grid.py marks every backend except the torch lane as needs-executor, gfx1010 as needs the user BLAS prefix, and campaigns (fp8-hammer, packed-dot, picker-waves, fp8-2000, sentinel-set) as needs-executor. ROADMAP.md lists the lanes; EXECUTOR.md defines the interface.

## Method findings

All paths are relative to training-data/. Line numbers are from the sanitized copies (replacements do not change line counts).

### fp16 NT / TN / TT at 2048^3 (Joe: NN 110.64, NT 111.71, TN 108.46, TT 38.25)

- The standalone script for this sweep is **not in either zip**. Joe's own pack README says so: `harness_pack/README.md:20-24` ("its standalone script has NOT been located yet").
- The method is recorded only in prose: `harness_pack/files/ledgers-data/SETTLEMENT-gfx1201-substrate-entries.md:134` and `harness_pack/files/ledgers-data/BATTERY-LOG.md:501-504`: "torch lane, pinned high, randn, event-timed loop, sclk ~2,523 MHz during loops". Neither says how each orientation was built (views vs copies), how many warm-ups/iterations, or whether the loop was one event pair or per-call events.
- `remaining/anychip-suite/jobs/s3_c1.py:262-263` stores the same four numbers as `i447_rocm_record` ("settlement, torch lane, stamped ~2523 MHz"), but that job itself measures Vulkan FP8 scalar shaders (`s3_c1.py:252-260`), not torch fp16.
- Closest code showing how Joe writes the four orientations in torch: `remaining/anychip-suite/jobs/s5_5700a.py:172-186` (#1890, **RX 5700 XT, BF16, emulated**, not the 9070 XT fp16 sweep). Lines 179-180: `NN: a @ b`, `NT: a @ b.t()`, `TN: a.t() @ b`, `TT: a.t() @ b.t()` with the comment "use transposed views directly; torch passes strides to the library". Lines 175-176 hold the copy forms (`b.t().contiguous().t()`) but are not the ones run. Timing `timeit` (lines 56-63): 3 warm-ups, then loop for 2.0 s, wall clock divided by count. Operands randn bf16 2048^3 (lines 52-54, 174).
- NT operand construction elsewhere: `remaining/anychip-suite/jobs/s3_ntwhy.py:101-103`: `Bm = randn(K, N)`, `Bt = Bm.t().contiguous().t()` "NT operand: logical KxN stored transposed"; `A @ Bt` is NT, `A @ Bm` is NN.
- Census layout label: `remaining/anychip-suite/jobs/s1_census_torch.py:62` runs `a @ b.t()` for FP16/BF16, and `s2_recheck4096.py:4-5` says the census fn is "a @ b.t() i.e. NT". So the session-1 4096^3 census (FP16 100.8, BF16 100.7) is an **NT** measurement, while `live_battery/pinned_hand_census.json` labels those cells `NN`. The 4096^3 NN settlement number is 135.41 (`BATTERY-LOG.md:505-506`), which is close to the engine's 131.9 on the NN cell.
- Engine comparison: `live_battery/runner.py:160-172` builds layouts as transpose views (NT = B transposed), matching Joe's view convention in s5_5700a. The engine does not pin clocks (`rocm-smi --setperflevel high` is used by Joe at `s1_census_torch.py:25-30, 47`).

### int8 GEMM (Joe: 235.9 TOPS at 4096^3)

- `remaining/anychip-suite/jobs/s1_census_torch.py:149-154`: `ai`, `bi` = `torch.randint(-8, 8, (4096, 4096), int8)`; op `torch._int_mm(ai, bi.t())`. `bi` is (M, M) row-major, so `bi.t()` is a (M, M) column-major view: physical layout NT.
- Timing `bench` lines 33-43: 3 warm-ups, 7 reps, each rep one CUDA event pair with `torch.cuda.synchronize()`, median. Rate = `2*M^3 / ms / 1e9` (line 154).
- Clocks pinned high before the run (lines 25-30, 47) and restored to auto at the end (line 209).
- No workspace env var is set anywhere in the census script; no `HIPBLASLT_WORKSPACE_SIZE` / `CUBLAS_WORKSPACE_CONFIG` assignment exists in either zip.
- Ledger: `harness_pack/files/ledgers-data/BATTERY-LOG.md:73` "INT8 | native | torch._int_mm 235.9 TOPS".
- Engine: `live_battery/runner.py:323-327` builds B as a column-major view the same way, and calls `torch._int_mm(a, b)` (line 351). The operand layout therefore matches Joe's census. Other differences visible in code: the engine does not pin clocks, and pinned census uses `reps=11` (`pinned_census.py:94`). Why the engine reads 78.8 is not explained by these scripts.

### fp8 e4m3 / e5m2 GEMM (Joe: 4096^3 ~236; 2048x2048x4096 e4m3 210 / e5m2 203)

- Torch route, census: `remaining/anychip-suite/jobs/s1_census_torch.py:107-109` calls `gemm_rate(..., scaled=True)` for `torch.float8_e4m3fn` and `torch.float8_e5m2`. Lines 56-60: `a`, `b` = `randn(4096, 4096) fp32 -> dtype`; scales `sa = sb = torch.tensor(1.0)`; op `torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)`. Same timing as int8 (3 warm-ups, median of 7 single event pairs), clocks pinned high.
- `b.t()` makes B column-major, which `_scaled_mm` requires. Ledger `BATTERY-LOG.md:71`: "FP8 E4M3 / E5M2 | native | 235.5 / 236.6 TF"; the pinned reference stores 236.0 marked approximate.
- Hammer torch harness: `remaining/anychip-probes/fp8-hammer/harness/fp8torch.py:65-71`: `aq` (M,K) row-major float8, `bq` (K,N) column-major float8, `out_dtype=torch.float32`; `prep_b` = `b_q_tensor.t().contiguous().t()` (line 71). Timing lines 55-63: 3 warm-ups, 5 reps, median of event pairs. Device picked by name "9070 XT" (lines 18-22).
- Raw hipBLASLt route (FP8 hammer, all four layouts): `remaining/anychip-probes/fp8-hammer/harness/fp8bench.cpp`. Layout -> transpose flags line 158 (`tn = TN||TT`, `nt = NT||TT`), set as TRANSA/TRANSB lines 181-183; operand shapes line 161. FP8 scales via `A_SCALE_POINTER`/`B_SCALE_POINTER` lines 184-191, compute type FP32 line 180. Output FP32, falls back to BF16 when refused (lines 20-21, 165). Heuristic workspace preference default 32 MB (`--ws`, line 656); workspace buffer allocated 256 MB (`MAXWS`, line 300, alloc line 687). `setenv("TENSILE_AUTO_GSU_ALGO","1",0)` line 679. Timing `timeAlgo` lines 214-227: 1 run + 2 warm-ups, one timed call to pick iteration count (50 / 10 / 3 / 1 depending on duration), then 3 rounds of that many iterations in one event pair, median of the 3 rounds.
- Engine differences visible in code: `live_battery/runner.py:355-358` calls `_scaled_mm` with `out_dtype` = bf16 (or fp16), while Joe's census and hammer torch harness use `out_dtype=torch.float32`. Joe also uses bf16 output in some later jobs (42 occurrences of `out_dtype=torch.bfloat16` vs 161 of float32 across the zips). The engine builds B column-major (`runner.py:328-331`), same as Joe. The engine sets `HIPBLASLT_WORKSPACE_SIZE` to at least 32 MiB (`live_battery/blas.py`). The fp8 blank in the pinned run is not explained by these scripts.


## Per-script rows

See inventory.csv (one row per script).

