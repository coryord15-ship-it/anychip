# AnyChip Grid Rules — S14/S15 additions (Cory, Jan 2 2027)

Sections 1-13 live in the run suite record; S14 and S15 below are the Jan 2 scope corrections, copied verbatim in substance from Cory's orders. AI-assisted (Muse).

## S14. Format by format (Cory, Jan 2 2027, 10:55 AM — "I said every format")

The grid is worked ONE FORMAT AT A TIME. A format is a unit of work: its
lanes — every question on the list, to depth, on ALL FOUR processors — are
grouped together and drained to completion before the next format's lanes
take the front of the queue. No interleaving formats across batches.
Order: BF16 first (Cory named it), then the roster in GRID-RULES.md order;
FP8's remaining cells close out on their turn like any other remainder.
On each tick: (1) identify the focus format (first incomplete format in
that order); (2) reorder the unrun lanes in queue.json so the focus
format's unrun lanes sit at the front, ahead of every other format's unrun
lanes (never disturb a running lane); (3) build and stage ONLY the focus
format's missing lanes until its full set is queued. The board's
per-format rows must visibly finish one at a time.

## S15. Every one (Cory, Jan 2 2027, 10:56 AM — "my every format for every idea on that list meant every one")

Scope is the FULL CROSS PRODUCT. Every idea on the 2,000-question list runs
on every format — no applicability trimming, no format excused from a
question, no per-format applicable totals. A question that does not fit a
format still gets its attempt on that format, and the outcome (RUNS /
WONT / EMULATED / NO PATH per the ladder) is the record. Every format's
total is 2,000 ideas — on the board, in the matrix, everywhere. Any
earlier "applicable totals" figures (1,913 / 1,831 / 1,762 / 1,512 and
the like) are void.

## S14 FORMAT BY FORMAT (Cory, Jan 2, 2027): the grid is worked ONE FORMAT AT A TIME. A format's lanes - every question, to depth, on ALL FOUR processors - are grouped and drained before the next format takes the front of the queue. Order: BF16 first, then the roster in GRID-RULES order.
## S15 EVERY ONE (Cory, Jan 2, 2027): scope is the FULL CROSS PRODUCT - every idea on the 2,000-question list runs on every format, no applicability trimming; every format's total is 2,000. Earlier applicable-totals figures are void.

## S16 NO SINGLE-CORE HOSTAGE (Cory, Jan 2, 2027): chunk massive cells to <=~10 min sub-cells; build a multi-core CPU path; every CPU lane records thread behavior; unproven-multicore CPU timing cells are redone in full on the multi-core build; CPU lanes get a pre-check probe verdict before they queue.
