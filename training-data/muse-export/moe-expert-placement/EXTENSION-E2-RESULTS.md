# Extension E2 -- The Lemonade Build as a Server

**Date:** Nov 29, 2026, ~3:54-4:07 AM EST
**Chain:** overnight extension link E2. Subject
throughout: the UD-Q3_K_XL
(`Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf`)
from LM Studio's models folder.
**Build under test:** Lemonade b1391 llama-server,
`version: 1.1.0-dev (build 12837, commit
3cadf644b)`, Clang 24.0.0, at
`D:\YourProject\moe-arm2\lemonade-b1391\build\
llama-server.exe` (ROCm 10.3, gfx1201).
**Clean-machine gate enforced before every arm**
(LM Studio empty, RAM free > 8 GB, GPU shared
< 400 MB and dedicated < 2,500 MB pre-load; idle
baseline tonight: 589 MB dedicated / 137 MB
shared). Server-reported timings only. Noise
floors on record (Batch 1): Vulkan bench +-0.2%,
ROCm server +-0.7%.

## Verdicts, one line each

1. **Lemonade serving (#E2-1):** the matched
   battery decodes at **168.69 tok/s** -- the
   bench advantage (174.39 tg128) holds in
   serving. It lands exactly where the bench
   ordering predicted: +17.4% over the LM Studio
   vendor ROCm server (143.72), -13.2% behind
   the official Vulkan server (194.44). The
   bench-to-server tool tax is ~5.7 tok/s, the
   same ~6 the matched test measured for Vulkan.
2. **ngram-mod on Lemonade (#E2-2):** the two
   wins **stack** -- whole-file rewrites run
   **2.44-2.46x** (154.4 -> ~378 tok/s), a
   *larger* multiplier than b12843's 2.15x
   because draft acceptance is token-identical
   while the base is slower. The endpoints
   nearly converge: ~378 (Lemonade+ngram) vs
   ~390 tok/s (Vulkan+ngram). Ordinary chat is
   flat (1.00x), as on b12843.
3. **test-backend-ops (#29 leftover):** **not
   present** in the Lemonade tree -- full
   recursive inventory found no such executable;
   nothing to run.

---

## Item 1 -- Lemonade server, matched battery

Method replicated exactly from
VULKAN-VS-ROCM-MATCHED-RESULTS.md: same model,
same flags, same 4-prompt battery (code / math /
story / chat), temp 0, 300 max tokens, one
unscored warmup (code prompt), two scored
passes, timings from each response's `timings`
block. Command line (identical to the matched
test but for the binary):

`D:\YourProject\moe-arm2\lemonade-b1391\build\llama-server.exe -m ~\.lmstudio\models\unsloth\Qwen3-Coder-30B-A3B-Instruct-GGUF\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf --host 127.0.0.1 --port 18099 -c 16384 -t 12 -np 1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`

Gate before launch: PASS (LM empty, RAM free
22.0 GB, GPU 589 / 137 MB). Loaded: GPU 14,803
ded / 250 shared MB; RAM free 8.9 GB. One
observation: the ROCm 10.3 runtime holds ~3.5 GB
more host RAM than either matched-test server
did loaded (12.4-12.5 GB free there); it stayed
stable at 8.8-8.9 GB through both passes, never
tripped the 8 GB discard line, and shared GPU
memory stayed at 250-260 MB -- no spill, no
discards.

### Decode (server-reported tok/s)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| warmup | 165.62 | -- | -- | -- | -- |
| 1 | 168.71 | 168.97 | 169.37 | 169.31 | **169.09** |
| 2 | 166.67 | 168.39 | 168.99 | 169.14 | **168.30** |

**Grand mean decode: 168.69 tok/s** (300 tokens
per generation). Pass-to-pass spread 0.79 tok/s
(0.47%), inside the +-0.7% ROCm server noise
floor.

### The three servers, matched battery

| Server | Decode (tok/s) | vs Lemonade |
|---|---|---|
| Vulkan b12843 (official) | **194.44** | +15.3% |
| **Lemonade b1391 (ROCm 10.3)** | **168.69** | -- |
| LM Studio vendor ROCm 2.83.0 | 143.72 | -14.8% |

Bench-to-server, same backends: Lemonade bench
tg128 174.39 -> server 168.69 (-5.70, -3.3%);
Vulkan bench 200.63 -> server 194.44 (-6.19).
The tool tax is the same ~6 tok/s on both, so
the bench ordering *is* the serving ordering:
a current ROCm build recovers most of the old
vendor engine's decode deficit at serving too
(+24.97 tok/s, +17.4%), and still trails Vulkan
by 25.75 tok/s (-13.2%) -- a gap ~19x the noise
floor: real.

Prompt-eval (reported with the matched test's
noise warning): pass means 697.1 / 929.6 tok/s
(grand 813.3). These prompts are short
(~35-60 tokens) and prompt_per_second is
dominated by fixed per-request overheads; the
load-bearing prefill record remains Batch 2's
bench comparison (Lemonade pp4096 4,548.92 vs
Vulkan 4,058.18). No prefill winner is claimed
from this table.

## Item 2 -- `--spec-type ngram-mod` on Lemonade

Method replicated exactly from Batch 2 run 2
(BATCH2-RESULTS.md, item 2): Batch 2's own
script with only the server binary swapped to
the Lemonade build. Fresh server per arm, gate
PASS before each. Server flags: `-ngl 99 -fa 1
--jinja -t 12 -np 1 -c 16384 -ctk q8_0 -ctv
q8_0` (+ `--spec-type ngram-mod` in the spec
arm). Workload: the same three constructed
Python files -- server-tokenized at exactly
**1,597 tokens** each tonight, confirming the
identical construction -- prompts ask to rename
a function family and return the whole file
(temp 0, max_tokens 2600). Control: one ordinary
chat prompt ("Explain what a hash map is in two
sentences.", max_tokens 300). Timings from each
response's `timings` block; acceptance from the
response `draft_n` / `draft_n_accepted` counts,
cross-checked against the server log's
`draft acceptance` lines.

| Task | Base | ngram-mod | Speedup | (b12843, Batch 2) |
|---|---|---|---|---|
| process_batch -> run_batch | 154.34 | 379.05 | **2.46x** | 180.47 -> 391.60 (2.17x) |
| compute_totals -> aggregate_totals | 154.46 | 377.75 | **2.45x** | 180.68 -> 388.88 (2.15x) |
| render_report -> build_report | 154.35 | 377.10 | **2.44x** | 180.66 -> 388.22 (2.15x) |
| Control (chat) | 167.44 | 167.56 | 1.00x | 189.10 -> 187.34 (0.99x) |

Draft acceptance: **0.74479** (1144/1536),
**0.72062** (1153/1600), **0.71688** (1147/1600);
mean drafted length ~47-49 tokens. The accepted
/ generated counts are **token-identical to
Batch 2's b12843 runs** -- same drafts, same
accepted tokens, different backend.

Output identity: each task's output SHA-256
prefix and character count are identical
between the base and ngram arms (6194 /
6362 / 6266 chars; hashes e4d9fb953ebb,
bc0a0f9f373d, 64bdd94d394a) -- the speculative
path returns the base model's output, only
faster, on this build too.

No shared-memory trip in either arm (loaded
14,963 ded / 234-260 shared MB).

**Do the wins stack? Yes.** N-gram speculation
multiplies whatever base it sits on; here the
multiplier is *bigger* than on b12843
(2.44-2.46x vs 2.15-2.17x) precisely because
acceptance is unchanged while the base rate is
lower. In absolute terms the two servers nearly
converge under speculation for rewrite work:
~378 vs ~390 tok/s (3% apart), where the same
workload without speculation sits 14% apart
(154.4 vs 180.6). For whole-file rewrites,
ngram-mod almost erases the backend gap; for
plain serving (item 1, and the flat control
here) it changes nothing.

## Item 3 -- test-backend-ops in the Lemonade tree

**Not present.** A recursive inventory of
`D:\YourProject\moe-arm2\lemonade-b1391\` found
`llama-server.exe`, `llama-bench.exe`, and the
usual `llama-*` tool set in `build\` -- no
`test-backend-ops` executable under any name.
Per the brief, that is the whole result: no
FLASH_ATTN_EXT / FLASH_ATTN perf numbers exist
from this tree.

## Gate log (summary)

| Arm | Gate result |
|---|---|
| Recon | LM empty, RAM 22.0, GPU 589/137, no llama procs |
| #E2-1 battery | PASS pre-launch; loaded 14,803/250, RAM 8.9 -> 8.8 stable, no trips |
| #E2-2 base arm | PASS; loaded 14,963/260, no trip |
| #E2-2 ngram arm | PASS; loaded 14,963/234, no trip |
| Final check | no llama procs; LM empty; RAM 22.0; GPU 589/137 |

Machine-state discards: **none.** Every arm ran
clean on its first attempt.

## Housekeeping / final state

- LM Studio was never loaded or reconfigured;
  final check confirms it running with **no
  models loaded**.
- No llama-server / llama-bench /
  test-backend-ops processes remain; GPU back
  at idle baseline (**589 MB dedicated / 137 MB
  shared**), RAM free 22.0 GB.
- Nothing installed or removed; the Lemonade
  tree was only read and executed.
- Jobs: `20261129-035405-ext-e2-recon`,
  `20261129-035517-ext-e2-battery`,
  `20261129-035932-ext-e2-ngram`,
  `20261129-040649-ext-e2-finalcheck`.
  ("failed" labels are the known Joe Link v1.0
  meta-save bug; every job's output is complete
  and ends with its DONE marker.)
