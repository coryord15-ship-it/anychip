# #50 — Postability gate: results

**Joe-side (this VM), Dec 31, 2026.** Queue #50 asked for the Dec 31
full-verification protocol to become a standing claim-packet function
instead of a one-off human order. Delivered as a written checklist doc:

**`~/workspace/anychip-inventions/POSTABILITY-GATE.md`** — contains:

- **§1 Claim-packet contents**: one-sentence claim with exact numbers;
  harness by name + VM master location; raw unedited results (nothing
  hand-typed); recorded environment per run (GPU/arch, stack/prefix,
  versions, commit SHAs, env vars incl. `TENSILE_AUTO_GSU_ALGO=1`, job
  ids, timestamps); input provenance (generator/seed/distribution, with
  friendly-input classes named as such); an explicit scope line.
- **§2 Kill-the-claim steps, in order**: (1) correctness vs an FP64
  anchor for *both* solutions in any comparison; (2) all stacks
  including stock, exceptions recorded in the packet; (3) random-input
  reruns for any error claim, input classes named; (4) environment
  cross-check against the recorded run; (5) duplicate-posting search
  before drafting, plus reading the target repo's AGENTS.md /
  CONTRIBUTING; (6) dead claims retracted in writing in the same files
  that carried them; (7) posting-rule screen — 5700/gfx1010 material
  board-only, never GitHub.
- **§3 Sign-off line**: claim + date + per-step checkmarks + packet
  location, explicitly noting the gate never substitutes for Cory's
  send go-ahead; and the standing disclosure line, verbatim:
  "AI-assisted (Muse)".
- **Worked example referenced throughout**:
  `~/workspace/anychip-probes/wave2-verification.md` — each step cites
  its wave-2 instance (#34 both-solutions FP64 checks, #37's 12/13
  merge-base exception, #35's retracted FP16/FP32 zeros, the hand-typed
  SHA incident behind the machine-written-pins rule).

**Pointer edit made**: one line added to the intro paragraph of
`~/workspace/anychip-inventions/PROBES-WAVE2-PLAN.md` pointing at the
gate doc (it fit naturally — the paragraph already ends "nothing posts
anywhere on these runs alone").

**Not done, by the task's rules:** QUEUE.md untouched (coordinator
marks #50 centrally); nothing posted anywhere; no PC/GPU runs — the
gate is a document, and per-slate verification re-runs under it still
need Cory's word, as the gate doc itself states.
