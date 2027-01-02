# Fresh-run rerun — rig results summary

Tree: coryord15-ship-it/anychip @ 280627fcd78760214574cec2175456fb2f764347
(HEAD verified exact, clean tree, fresh HTTPS clone as documented.)
Rig: RX 9070 XT (gfx1201) + RX 5700 XT (gfx1010) + gfx1036 iGPU,
Ryzen 9 9900X3D, ROCm 7.2.4. Steps 3-15 of AGENTS.md executed
2027-01-01 by Muse (Joe) under the owner's approvals.

- Install: venv + pip install -e .[dev] exit 0; --version 0.1.0.
- deps check (rig): 14 entries — present 8, needs-evidence 2,
  wrong-version 1, missing 3. Gaps: pytorch-rocm (missing; the check
  does not see the rig's gpu-venv torch), vulkan-radv (found Vulkan
  1.3.275 vs pin RADV 25.2.8 / Vulkan 1.4.318), aiter (missing,
  UNPINNED), asan-diagnostic (missing, UNPINNED).
  pinned_lane_ok: false. Dry-run installed nothing (owner's fence).
- inventory: 11 devices; ROCm rows name gfx1201/gfx1010/gfx1036.
- chip init --device gfx1201: exit 0; added unit
  unit_c977798489661b4c (included in this PR).
- questions stats: DERIVED tags source, 2000 questions, no FIXTURE.
- pytest on the rig: 6 failed / 357 passed / 3 skipped. All 6 in
  tests/test_compare.py, caused by chip init's second unit
  (n1-honesty assertions). DOC-ORDER DEFECT: documented order
  (chip init step 8 before pytest step 10) breaks the suite on a
  rig whose chip already has records.
- plan: exit 0. Fake run --stop-after 8: exit 0.
- LIVE run (step 13): exit 0 in ~60 s, 9,072 cells, dry_run false,
  verification UNVERIFIED (tool's own label); live power/thermal
  reads captured. Full output: live-run-output.txt in this folder.
  Per the repo's own disclosure, this is the stage-0 validity
  snapshot plus wall records — the per-family live harnesses live
  outside this tree.
- report gfx1201: exit 0; card carries the settled values and
  self-marks 29 verdicts STALE.

The full narrative log (FRESH-RUN-RERUN-LOG.md) follows in a
separate commit once its transfer to the rig lands; this summary
carries the same verdicts.
