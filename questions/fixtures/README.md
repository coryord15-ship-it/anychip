# Question-battery fixtures

These files are **FIXTURE DATA**. They are not the committed
2,000-question catalog.

The real expansion files (`FORMAT-ROSTER.md`, `GRID-RULES.md`,
`QUEUE.md`, `fp8-2000-ideas.md`, `fp8run-*.md`) were not in this
tree when Phase 12 landed. The loader reads those files from the
repo root, `campaigns/fp8-2000/`, `questions/`, or
`questions/catalog/` as soon as they are committed.

Until then:

- Question ids and families come from the committed FP8 ledger
  (`campaigns/fp8-2000/LEDGER.md`).
- Question text is fixture text labelled FIXTURE DATA.
- Tag assignment follows the designed counts in the Phase 12
  order (CORE 1,430 / ROLE 250 / SCALEQ 103 / HOME 87 /
  FLOATSPEC 82 / BLOCK 48) using the family mapping in
  `GRID-RULES.md` in this folder. That mapping is fixture data,
  not the uncommitted GRID-RULES.
- No measured numbers are invented. Every per-format row stays
  UNVERIFIED until a live run.
