# Live harness binding for `battery_scheduler.py`

The binding spec that closes the scheduler's stated gap — "live GPU
harnesses aren't bound to the scheduler yet (a live cell currently
records that as a wall)". Written 2027-01-01 (AI-assisted (Muse))
from `battery_scheduler.py` on this branch and the campaign/WHY-phase
harness record. Paths are the box's (Cory's Linux PC) unless marked VM.

## The contract the scheduler already defines

`run_battery(..., runner=obj)` accepts any object with:

```python
def setup_cost(self, cell, group_fields) -> float: ...
def run(self, cell, *, size, reps, stage) -> dict: ...
```

`run()` must return a dict with:

| key | requirement |
|---|---|
| `status` | one of `"ok"`, `"wall"`, `"crash"`, `"hang"`, `"timeout"` (anything else raises) |
| `elapsed_s` | float, required (indexed directly) |
| `setup_s` | float (defaults 0.0) |
| `metric` | float or None; the sentinel path uses it, falling back to `elapsed_s` |
| `wall_reason` | string when `status == "wall"`, else None |
| `simulated` | `False` for live runs |

The cell dict handed to `run()` carries: `id`
(`"{format}/{family}/{size}/{layout}"`), `format`, `family`, `size`,
`shape` (`"{size}^3"` — cells are cubes), `layout`
(`NN`/`TN`/`NT`/`TT`), `accumulator`, `run_path`
(`native`/`built`/`emulated`, assigned from the Stage 0 census),
`checkpoint`, `kernel`, `format_status`, `value_tags`, `anomaly`.
Stage 1 calls `run(cell, size=64, reps=1)`; Stages 2–3 use the
cell's own size and `full_reps` (5). The sentinel cell is
`fp16 / sentinel / 64 / NN`, called with `size=64, reps=1`.

Until a binding like the one below is passed in, the default
`LiveRunner` returns the wall
`"no live harness bound for this battery cell in this tree"` for
every live cell. Binding = replacing that runner, not patching the
scheduler.

## Submission channel (how anything runs on the box)

GPU work runs as a Joe Link job on the Linux agent (endpoint read
from the `ANYCHIP_BOX_AGENT` environment variable, as in
`run_verification.py`), submitted from the VM with:

```sh
python3 ~/workspace/joe-link/ls-submit.py <job-name> <job-script.py> <wait_s>
```

The job script (Python) invokes the harness binary, writes the full
output to a file under `~/fp8-2000-run-out/` on the box, and prints
the result lines. The agent's returned output is tail-capped
(~8 KB), so job scripts print only the JSON result lines and keep
bulk data in the output file. One job at a time; the submitter
retries while the agent is busy. Wrapper examples:
`~/workspace/anychip-probes/fp8-2000-run/jobs/why_*.py`.

## Harness A — `whybench` (the live single-cell GEMM harness)

- **Where:** binary `~/why-phase/whybench` on the box, source
  `~/why-phase/whybench.cpp`. Built in WHY-phase session 1
  (Jan 1, 2027); a hipBLASLt bench generalised from the wave-2/3
  Prob-pattern bench.
- **One-cell argv** (one invocation = one cell):

```sh
~/why-phase/whybench <mode> <fmt> <layout> <M> <N> <K>
# battery cell mapping: M = N = K = cell["size"], layout = cell["layout"]
# fmt token map: fp16->fp16, bf16->bf16, fp32->fp32,
#                fp8_e4m3->e4m3, fp8_e5m2->e5m2
```

- **Modes:** `cands` (enumerate + time every heuristic candidate —
  the `pick_atlas` family), `wscurve` (pick-vs-workspace curve),
  `runidx` (run one candidate by index), `bpick` (batched picks;
  added in WHY session 2).
- **Output:** one JSON object per line on stdout (candidate index,
  timing, error vs the FP64-grade reference where the mode grades).
  The job wrapper collects lines starting with `{`.
- **Return mapping for the binding:** `status="ok"` when the job
  exits 0 and ≥1 JSON line parsed; `metric` = the pick's TFLOPS for
  `pick_atlas` (rel-L2 where the mode grades error); a format with
  no hipBLASLt path returns 0 candidates → `status="wall"` with the
  reason naming the missing path (a result, not a park);
  job timeout → `"timeout"`, agent-reported kill → `"hang"`,
  nonzero exit with no output → `"crash"`.
- **`reps`:** today's job wrappers invoke the binary once per shape;
  the binding loops the invocation `reps` times inside the job
  script, sums `elapsed_s`, and averages `metric`.
- **`setup_cost`:** no harness-side setup accounting exists today;
  return `0.0` and fold job-submission overhead into `elapsed_s`.
  (Stated plainly so nobody reads the field as measured.)
- **Sentinel:** map the sentinel cell to
  `whybench cands fp16 NN 64 64 64`; `metric` = the pick's TFLOPS.
- **Coverage:** the hipBLASLt GEMM families for
  fp16/bf16/fp32/fp8_e4m3/fp8_e5m2 on gfx1201 (the 9070 XT).
  gfx1010 cells are **not** served by whybench — the 5700 XT's gate
  is the suite in this folder (`run_verification.py`), which is a
  pass/fail gate, not a per-cell harness.

## Harness B — `fp8bench` / `statebench` (FP8 mode bench)

- **What:** the FP8 Hammer's C++ bench (`fp8bench.cpp`), extended in
  campaign session 7 into `statebench` (assembled by
  `~/workspace/anychip-probes/fp8-2000-run/jobs/make_statebench.py`
  from `fp8bench.cpp` + `statebench_modes.inc`); compiled on the box
  per session and driven by job scripts in
  `~/workspace/anychip-probes/fp8-2000-run/jobs/`.
- **Modes:** `pick`, `ldpad`, `batch`, `splitk`, `degen` (fp8bench);
  `heur`, `batchws`, `wsmin`, `wsdirty`, `wscanary`, `wsstreams`,
  `handles`, `reset`, `capture`, `gnode`, `wsplace`, `firstpick`,
  `envflip`, `capturebatch`, `wsalloc` (statebench additions).
- **Role in the binding:** the FP8-specific families whybench does
  not cover (workspace/state behaviour, LD sensitivity, batched
  picks). Same submission channel and return mapping as Harness A.

## Harness C — VM-side exact lanes (no GPU)

- `~/workspace/anychip-probes/fp8-2000-run/harness/fp8ref.py`
  (exact-arithmetic reference; refuses NaN by construction) and
  `fp8bulk.py` (bulk emulation lane) grade the storage-error
  families (`floor_ceiling_census`, `scale_statistics`) for the FP8
  splits on the VM, no agent job needed. A binding for these
  families is a direct Python call, with `metric` = clamped rel-RMS
  (overflow share reported alongside, per campaign discipline).

## Not bound today (named, so their walls name the right gap)

- `role_grading` serving legs and the activation-capture work —
  these exist as bespoke per-question job scripts
  (`jobs/state_*.py`, `jobs/accum_lab*.py`, `jobs/a1_capture*.py`
  in the campaign tree), not as one callable harness; binding them
  is one wrapper per script family, still to be written.
- `accumulator_autopsy` beyond whybench's candidate modes.
- GGUF quant types and the quant *methods* (GPTQ/AWQ/EXL/HQQ/
  SqueezeLLM/AutoRound, vector/lattice family) — no live harness
  exists; the fake-quant harness under construction in the
  zero-blocked program is their intended vehicle.
- gfx1010 per-cell work — see Harness A's coverage note.

A cell in an unbound family should keep recording a wall — with
`wall_reason` naming the specific missing harness from this list,
which is the scheduler's own convention ("wall recorded as a
result", never a BLOCKED park).
