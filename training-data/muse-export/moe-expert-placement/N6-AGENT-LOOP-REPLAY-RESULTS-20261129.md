# N6 -- Agent-Loop Replay: A Real Session Number for the Stacked Recipe

**Date:** Nov 29, 2026, ~12:40 PM EST (N-queue, link 4 of Bob's order)
**Question (Bob, review #14 §5 N6):** E5's stacked-recipe battery
produced pass means of 236.46 / 353.28 tok/s (grand mean 294.87),
but the battery repeats identical prompts at temperature 0, so
ngram-mod had memorized the answers. What does the stacked server
actually do in a real agent loop -- same growing prefix, **new**
work every turn?
**Job:** `20261129-123945-n6-agent-loop` (its "failed" label is
the known Joe Link v1.0 meta-save WinError 5; the payload ran end
to end -- "N6 AGENT LOOP DONE" -- and the final state verified
clean). Recon job `20261129-123750-n6-recon`.

## Method

- **Server:** the exact E5 stacked recipe on official Vulkan
  b12843 -- `-c 16384 -ctk q8_0 -ctv q8_0 -t 12 -np 1 -ngl 99
  -fa 1 --ubatch-size 2048 --spec-type ngram-mod --jinja`,
  prompt cache at pure defaults, one fresh server, one session.
- **Gate:** PASS before launch -- LM Studio empty, RAM free
  20.2 GB, GPU 624 / 83 MB (idle baseline).
- **The session:** 5 turns in ONE conversation, full history
  resent each turn (the chat-completions shape a real agent
  uses). Every turn appends new material and asks for new work;
  no request repeats:
  1. **analyze-client** -- presents `joe_link.py` (the real
     100-line Joe Link client), asks for an end-to-end analysis
     and its blocking/failure points.
  2. **diagnose-status** -- appends a (constructed) slow
     `status` tool result (31.2 s for one call), asks for the
     cause and a fix.
  3. **write-helper** -- appends `knob-sweep.py` (the real
     219-line bench script), asks for a `wait_for_gate()` helper
     written in its style.
  4. **fix-traceback** -- appends a (constructed) locale-parsing
     traceback from that code path, asks for diagnosis + a
     revised function.
  5. **summarize** -- appends a (constructed) 3-passed test
     output, asks for the session wrap-up.
- **Turns are CONSTRUCTED, labeled as such.** Bob's spec said
  "5 saved real turns," but the recon found no saved agent-loop
  turns on the box: the only candidates under `D:\YourProject`
  were two Prospector `SESSION_REPORT.md` run reports, plus LM
  Studio GUI conversations under `.lmstudio\conversations` --
  none of them agent-loop turn logs for this model. The two code
  files at the session's core are real project files, read
  verbatim; the three tool-result payloads are constructed.
- **Sampling (Cory's real settings, per Bob):** temperature 0.7,
  top-p 0.8, top-k 20; max 500 tokens per turn.
- **Timings:** server-reported only. Note the field semantics,
  cross-checked against the server log's prompt-eval lines
  (identical every turn): `timings.prompt_n` counts the tokens
  **newly processed** this turn; `timings.cache_n` counts the
  prefix tokens served from the slot cache. Presented prompt =
  prompt_n + cache_n.

## Results -- per turn

| Turn | Presented | Cached | Processed | Prompt ms | Prompt rate (processed) | Decode tok | Decode tok/s | Draft acc. |
|---|---|---|---|---|---|---|---|---|
| 1 analyze-client | 948 | 0 | 948 | 203.3 | 4,662 | 378 | **183.80** | -- |
| 2 diagnose-status | 1,554 | 1,325 | 229 | 94.0 | 2,437 | 447 | **195.70** | 60/128 (47%) |
| 3 write-helper | 4,635 | 2,000 | 2,635 | 650.9 | 4,048 | 153 | **168.57** | -- |
| 4 fix-traceback | 4,969 | 4,787 | 182 | 104.8 | 1,737 | 256 | **249.40** | 109/128 (85%) |
| 5 summarize | 5,308 | 5,224 | 84 | 74.1 | 1,134 | 187 | **167.10** | -- |
| **Session** | **17,414** | **13,336** | **4,078** | **1,127.1** | -- | **1,421** | **192.88** | -- |

Reply heads confirm each turn did its own new work (client
analysis; timeout diagnosis; the helper code; the locale-parse
fix; the wrap-up) -- nothing was a regeneration of a prior
answer. Turn 3 stopped early at 153 tokens (the model ended the
reply after the code + usage note); that is real behavior at
temp 0.7, reported as-is.

## The honest session figure

**A real 5-turn agent loop on the stacked recipe decodes at
192.88 tok/s overall -- 1,421 generated tokens in 7.37 s of
generation -- statistically the plain fresh-prompt rate
(~193-194), NOT 236-353.** Per-turn decode sat in the
167-196 tok/s band as context grew from 948 to ~5,500 tokens,
except turn 4's 249.40, where ngram-mod's drafts hit 85%
acceptance on a reply that reuses code from the context. That
is the truthful version of E5's repeat bonus: in a real loop
ngram-mod pays out **opportunistically** (when the new answer
reuses session material), not as a blanket session multiplier.

**Where the stack's win actually shows in a real loop is
prefill, and it is large:** the five turns presented 17,414
prompt tokens in total, but **13,336 of them (76.6%) came from
the slot cache** -- only 4,078 tokens were ever processed, for
1,127 ms of prompt time across the whole session. Turn 5
re-presented a 5,308-token history and paid 74 ms for it. The
cache, not the speculation, is what makes a long agent session
cheap on this recipe; ubatch 2048 kept the genuinely-new
material fast (turn 1's cold 948 tokens at 4,662 tok/s; turn
3's 2,635 new tokens at 4,048 tok/s).

Total server time for the session: 8,494.6 ms (1,127.1 prompt +
7,367.5 decode) for 5 turns and 1,421 output tokens.

## Caveats, plainly

- **Post-load free RAM sat at ~7.0 GB** (pre-load 20.2 GB; the
  server's ~13 GB host footprint, the same delta E5 recorded).
  My in-job trip flag (free RAM < 8 GB) fired on that footprint
  after every turn. Nothing else degraded: shared GPU memory
  never exceeded 249 MB (no spill; E5's loaded baseline was
  ~267 MB), and decode rates show no degradation against the
  record. The pre-load gate -- the gate's actual definition --
  passed clean. Reported so the number is on the record, not
  buried.
- Small-n prompt rates on turns 2/4/5 (84-229 processed tokens)
  are noisy by construction; the ms and token counts are the
  load-bearing figures there.
- One session, one pass, no repeats -- this is a session
  measurement, not a bench mean. The decode band (167-196)
  across five dissimilar turns is the spread to quote.

## Housekeeping

- Server killed at the end; final state verified: no
  llama-server processes, LM Studio empty (a bystander
  throughout), RAM free back to 20.2 GB, GPU at idle baseline
  (624 / 83 MB).
- Server log: `%TEMP%\n6-agent-loop.log` on the PC. Job script:
  `~/workspace/joe-link/n6-agent-loop.py` (session files
  embedded verbatim).
