# FRESH-RUN-LOG — AnyChip first-timer run

Started: 2027-01-01 ~16:15 ET, on Cory's direction ("run anychip like its the
first time you seen it, by reading everything from the github").
Driver: Muse (Joe), following the repo's own docs only.
Repo HEAD at start: db3ed721654d73de515d45f870db2c94f3045d68
(merge of PR #30, cursor/compare-best-known-phase15-1498).

## Docs read, in newcomer order

README.md → AGENTS.md → LEARNING.md → RUNBOOK.md → ROADMAP.md →
SUGGESTIONS.md → CONTRIBUTING.md → chips/LAYOUT.json.

## The path the docs prescribe

1. `pip install -e .[dev]` (README quickstart, LEARNING.md).
2. `anychip inventory` → `anychip chip init` → `anychip coverage gfx1201` →
   `anychip validate chips/amd/gfx1201` (README quickstart).
3. RUNBOOK fixed sequence: detect (inventory) → plan (scheduler dry-run) →
   run (dry-run default; live only when a human asked — Cory asked) →
   verify (attribution + tops_v1) → report → submit (optional, only if
   asked — NOT asked, skipped).
4. Staged battery (README "Staged battery"): stage 0 validity+census,
   stage 1 pilot, stage 2 value-ordered full runs, stage 3 deepest last;
   sentinels every 25 cells; results.jsonl with boundary fields; --resume.
5. Records land in chips/<vendor>/<chip-id>/ per LAYOUT.json; data PRs on
   data/<chip-id>/<topic> branches; Cory merges. Nobody pushes to main.

## Progress before the security stop (2027-01-01 ~16:20 ET)

- VM (Joe's box): fresh venv, `pip install -e .[dev]` exactly as documented —
  clean, 12 s. Quickstart commands run: `anychip inventory` (VM devices
  only: EPYC CPU + llvmpipe; walls recorded for ROCm/CUDA/Intel/NPU/Metal,
  exactly as the docs promise — no fake results), `anychip detect`,
  `anychip coverage gfx1201` (works; names live_full_battery UNVERIFIED and
  recommends gaps + confirmation subset), `anychip validate
  chips/amd/gfx1201` → "data-validate passed", `anychip questions stats`
  (self-declares FIXTURE DATA; 2,000 questions, 169,375 instances),
  `anychip dtype-matrix stats` (2,771 cells), RUNBOOK plan step:
  `anychip plan --catalog planned` OK; scheduler plan-only: 9,072 cells
  after the applicability filter (10,976 unfiltered — matches README).
- PC recon (inventory-first, Cory's C6 question): NO anychip checkout
  existed anywhere on the box. Already present: ROCm 7.2.4, system
  hipBLASLt, MIOpen, cmake, git 2.43, Python 3.12.3, glslang 15.1.0,
  SPIRV-Tools v2025.1 (the older toolchain — the native-FP8 compiler
  wall from battery session 2 stands). NOT present: aiter. GPU idle.
  → Cory's guess was mostly right: the ROCm-side libraries are already
  there; only aiter and a newer shader toolchain are missing.
- PC setup job: `git clone` of the public repo to ~/anychip-fresh on the
  box succeeded (HEAD db3ed72, identical to the VM clone; 20 MB);
  venv + `pip install -e .[dev]` succeeded with the same package set.

## STOP — security check (2027-01-01 ~16:21 ET)

The exec result carrying the PC setup job's output failed the runtime's
execution-risk check. Per the notice: the cloned/installed content must
not be run, tested, imported, or built further on my own authority, and
continuing requires Cory's explicit go-ahead given in plain words with
the risk stated. The live run (RUNBOOK run step on the box: inventory /
detect / plan / live battery / verify / report) is therefore NOT
started. Nothing is broken; the clone and venv sit on the box unused.
Decision needed from Cory: proceed with executing the suite on the PC,
or not.

## First-timer defects and observations

(Verbatim entries appended as found. Format: doc/source, what it says,
what happened, what a first-timer would conclude.)

### D1 — No deps/library manifest in the repo
- Source: task expectation vs tree.
- The install story in every doc is a single line: `pip install -e .[dev]`.
  There is no deps/library manifest document in the tree (only
  campaigns/fp8-hammer/MANIFEST.md, an unrelated campaign manifest).
  A first-timer whose box lacks ROCm-side tools (glslang, spirv-tools,
  aiter) gets no in-repo list of what else the suite expects.
- First-timer conclusion: the Python package is the whole install; system
  library expectations are undocumented.

### D2 — Phase 12 real catalog not committed; loader runs on fixtures
- Source: ROADMAP.md Phase 12 "Depends on: Joe committing
  fp8-2000-ideas.md, fp8run-*.md, FORMAT-ROSTER.md, GRID-RULES.md,
  QUEUE.md."
- Those files are absent from the tree; only fixture copies of
  FORMAT-ROSTER.md / GRID-RULES.md exist under questions/fixtures/.
  README's question-battery entry says the loader uses FIXTURE DATA in
  that case — so `anychip questions stats` reports fixture counts, not
  the real 2,000-question catalog.
- First-timer conclusion: the question axis exists but is running on
  labelled fixture data until the catalog is committed.

### D3 — README quickstart's `anychip chip init` fails as written on a multi-device machine
- README quickstart (and LEARNING.md) show bare `anychip chip init`.
- On the VM it answered: "anychip chip init: several devices found; pass
  --device with a stable id or alias" and stopped. The docs' own
  LEARNING.md "For AI agents" section does mention `--device`, but the
  quickstart path a newcomer follows first does not.
- Workaround (recorded after the fact): pass --device. Minor friction,
  self-explanatory error message.

### D4 — `anychip --version` does not exist
- A first-timer's reflex after install is `--version`. The CLI has no
  such flag; it prints the usage banner. Version is only visible via
  pip metadata. Cosmetic.

### Note (not a defect) — the live battery's honesty is in the source and the README
- battery_scheduler.py's LiveRunner records, for every live cell:
  status "wall", reason "no live harness bound for this battery cell in
  this tree; wall recorded as a result". README's Staged battery section
  discloses the same in plain words. A first-timer running the full
  staged suite live today gets a real stage-0 validity snapshot plus
  9,072 wall results — the tool says so up front, in advance, which is
  the correct behaviour; the gap is that the confirmation-subset rigs
  and per-family live harnesses live outside this tree.
