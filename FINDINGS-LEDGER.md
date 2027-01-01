# Findings ledger

Generated index. The source of each entry is
`chips/<vendor>/<chip-id>/findings.json`. Rebuild with
`anychip findings sync`.

The upstream pipeline as a ledger: `findings-ledger.json` carries one
entry per finding that left (or is staged to leave) this project —
duplicate-search queries and matches, reply-vs-new-issue decision,
the owner's approval with timestamp, post URL, a 7-day movement
deadline, what counts as movement, and the date it went to our page
(the AI & Chip Findings Board).

Rules:
- Creating or editing the ledger posts nothing. Drafts stay marked
  NOT POSTED until the owner releases them by name.
- Movement is checked at the deadline: a maintainer response, a
  label/milestone change, a linked fix, or closure. Our own follow-up
  comments are not movement.
- Fields the source records do not carry stay null and say so —
  never backfilled from memory.
- Every entry is tied to `upstream.lock.json` stack versions
  (`measured_on`). When the current lock differs from that stack,
  the finding is STALE until re-graded.
- Disclosure wording in anything posted is "AI-assisted (Muse)".

Seeded Jan 1, 2027 with 16 entries: 11 posted items (rocm-libraries
#18669 + the #14828 comment + the #46/#48 follow-ups, PR #16616
re-validation, #18474 rounds 1–2, the Dec 30 llama.cpp scout
comments, #33039, PRs #211675 and #36011, rx5700xt-rocm #2), 1 held
reply (#18474 workaround — Cory's hold, Dec 31, 2026), 2 held drafts
(the FP8 lane-schism arms), and the #18474 round-1 entry carries a
known defect: its disclosure line says "(Claude)" where the standing
disclosure is "(Muse)" — editing it is the owner's call.

A 17th entry was added later on Jan 1, 2027:
F-18669-fp16tt2048, the FP16 2048^3 TT/NN orientation cliff on
gfx1201 (TT 38.25 TF vs NN 110.64 TF, settlement-measured),
recorded at Grok's request via Cory so a fix pack can be
generated from it. Duplicate search first: no ledger entry and
no upstream issue records this defect (adjacent picker-class
items are named in the entry). Status: RECORDED — NOT POSTED.
