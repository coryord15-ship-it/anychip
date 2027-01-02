"""Shadowpixel queue supervisor - JOE'S BUILD (2026-10-15).

A from-scratch supervisor for the Dropbox queue folder, written to do ALL the
work in the queue and to keep standing watch over it (M6-PIPE-006). It sits
BESIDE Claude's sp_supervisor.py in sp-launcher\\ and touches none of his
files; it shares his folder layout, model ids, and control habits so the two
are interchangeable at the bat.

    sp-launcher\\queue\\    one prompt .md per task (header + ## Spec + ## Prompt)
    sp-launcher\\work\\     per-task progress (plan.txt / done.txt / attempts)
    sp-launcher\\media\\    finished tasks, filed media\\<category>\\<task>\\

Commands (driven by "Shadowpixel Queue - Joe.bat"):
    run       the watcher: work the queue in filename order; when nothing is
              runnable, WAIT and rescan every 60s (never exits on empty).
              PAUSE finishes the current item, then holds. UNLOAD stops the
              watcher dead and frees the GPU.
    pause     ask the watcher to pause after the current item
    unload    stop the watcher NOW and free the GPU
    status    queue counts, per-task state, last log lines

What is different from Claude's build, and why (Joe's review, 2026-10-15):
  1. His cmd_run EXITS when the queue empties or only waiting/failed tasks
     remain (and frees the GPU). A queue meant to run for months - with new
     tasks dropped in from Dropbox at any time - needs a standing watcher.
  2. His text runner caps a reply at 3,500 tokens in a 12k context. The
     code-draft tasks now in the queue demand COMPLETE implementations, so
     that cap truncates drafts mid-file. This build loads the model with a
     32k context, allows 12,000 tokens per call, and STITCHES continuations:
     if a reply hits the cap, it asks the model to continue exactly where it
     stopped (up to MAX_PARTS parts) and concatenates the parts.
  3. His image runner hardcodes "full-body character concept" framing and a
     fixed module negative for every image task, and ignores a task's own
     ## Negative section (M6-PIPE-007). This build uses the task's Prompt as
     the positive (plus the house style line), honors ## Negative when the
     task carries one, and reads optional ## Items / ## Size sections.
  4. Failed tasks: his are skipped for the rest of a run and only retried on
     a manual START. Here a failure parks the task with a cooldown and a
     bounded retry count (attempts.json in its work folder); the watcher
     moves on and comes back later. A parked task retries early if its
     queue file changes.
  5. Finished work files under media\\<category>\\<task>\\ (category = the
     task's `out:`), and code/writing results also copy to the local Dropbox
     sp-joe\\<category>\\<task>\\ when a Dropbox folder is found.

Kept from Claude's build because it was right: item-level resume (a crash
loses at most the item in progress), WAITING kinds never block runnable
tasks, one big model at a time on the 16 GB card (LLM and ComfyUI unload
each other), keep-awake while working, pid-file single-instance guard,
per-item try/except - a bad task logs and the queue moves on.

NIGHT PATCH 2026-10-16 (Joe, after freezes #1-#3): the old build blocked
on ONE chat call with a 3600s timeout and no streaming - when LM Studio
died mid-call the watcher sat silent for an hour, indistinguishable from
a working one. This build (a) STREAMS every completion and treats 120s
without a token as a dead model: the call aborts, the attempt is logged
as a WATCHDOG failure, and the task takes the normal cooldown path;
(b) runs a TICKER: every 60s the watcher logs what it is doing (task,
part, ~tokens, elapsed, model health, queue left) and rewrites Dropbox
sp-joe\\NOW-WORKING.txt, so Cory can read the pipeline's live state from
his phone and the file's mtime is a liveness signal on Joe's side too;
(c) checks that LM Studio's server actually ANSWERS before trusting a
load, and says which problem it found (dead server vs failed load);
(d) loads the model at context 8192 (Cory's settled LM Studio config)
instead of forcing 32768 - the 32k KV footprint is a named suspect in
the Oct 16 freeze log and the flat ~8.65 tok/s ceiling.

UNTESTED on the PC: Joe wrote this on a Linux VM. First run: use the
selftest task (4 tiny items) and watch one real text task finish before
trusting it with the big queue. Claude can verify on Sunday.

NOTEPAD VARIANT (2026-10-16): this copy adds Cory's notepad loop to the
TEXT runner only - PLAN (think on paper) -> SCAN (check the thinking
against the spec) -> DRAFT (parts carrying plan + corrections + a
running state note) -> CHECK (mechanical, then a chunked model check)
-> one REPAIR pass - and files plan.md / check.md beside answer.md as
the paper trail. Every notepad stage failure degrades toward the base
behavior for the rest of that task: a broken notepad never loses a
draft. Load logic, the media path, cooldown/attempts, queue parsing,
and the ticker are byte-identical to the base build. NOT LIVE: staged
for the notepad A/B, which waits for the Q4_K_P build's standard exam.

FIX2 PATCH (2026-10-16, Joe - after the notepad A/B collapse graded in
pilot-q4/NOTEPAD-808-810-EARLY-GRADE.md): the first notepad run shipped
stage REASONING as answer.md on all three exam cards, and its
string-presence re-check stamped PASS on all three (809 passed an
interface check on the bare word "class"). This build hardens the stage
plumbing, six ways: (1) answers are assembled ONLY from the CONTENT
channel of draft/repair calls - deliberation is filed in the paper
trail, never in the deliverable, and a stage that returns prose instead
of draft text fails loudly; (2) repair output is validated as draft
text before it may replace a chunk, and a repair pass that lands
nothing fails the card; (3) the mechanical check is STRUCTURAL - a
planned interface counts only as a definition with a body inside a
code fence, sections must appear as headers, truncation markers and
broken endings fail; (4) the model check must answer in a strict
per-chunk format - unparseable output FAILS the check loudly, never
passes silently; (5) a card completes ONLY when its final answer
passes the structural gate - on failure the task stays queued (normal
attempts/cooldown path), the refused text files as answer.rejected.md
beside a check.md that says why, and answer.md is never written;
(6) archive() no longer nests output/output/ when a stem is re-run.
Model loading (adopt-only), cooldown/attempts, the pause file, the
review warning in _TEXT_SYSTEM, and the standard drafting path are
unchanged.

fix7 (2026-10-18, Joe, on Cory's order - the checker-stage investigation):
the model CHECK stage was failing cards at every context size on BOTH seat
models with 'check chunk 1 unparseable'. Root cause: the check call used
the MERGED channel resolution, so when a reasoning model's verdict never
reached the content channel the supervisor parsed its deliberation with
the pipeline's strictest parser, on the pipeline's smallest generation
budget (1200 tokens - a reasoning model is routinely capped mid-thought
before it answers). Three fixes: (1) the check now uses the SPLIT call
and parses ONLY the visible content channel - reasoning is never parsed
as a check, and empty content is a failed CALL, not a failed card;
(2) NP_CHECK_MAX_TOKENS rises 1200 -> 3000 so the model can finish
thinking and still deliver the verdict; (3) an unparseable or empty
check reply is retried up to NP_CHECK_CALL_TRIES total tries with a
format reminder appended, before the stage fails the card - a format
slip no longer costs a full redraft. The strict parser itself (fix2
fix 4) is UNCHANGED: an unreadable check still never certifies a chunk.
Also: the mechanical gate no longer demands spec-scaffolding headers
('Engine facts', 'CONTEXT', 'TASK', 'RETURN FORMAT', 'STANDING RULES')
as draft sections - that extraction FAILed every draft including
shipped ones, training everyone to ignore FAIL lines.

fix8 (2026-10-19, Joe, on Cory's reliability-trials order): the
mechanical CHECK gains a signature/consistency layer (stage 4a2,
_np_signature_layer). The fix2 structural gate proves a planned
interface is DEFINED with a body; it never compares the definition's
shape against the contract, never inspects declarations, and never
scans call sites. Hand-grading the Oct 18-19 world-builder burn caught
all three gaps in drafts the gate had passed (1220's sibling stubs
contradicting the family contracts; 1219 calling an undeclared fence
getter). The layer checks contract shapes stated in the SPEC against
every declaration/definition in the draft's fences, and fails calls
that are silently invented (no declaration, definition, spec contract,
or TODO-marked assumption). Everything else about the pipeline -
stages, budgets, cooldowns, the model check, the repair pass - is
byte-identical to fix7. NOT LIVE: staged for Cory to deploy through
pc-launcher like every prior fix; validated off-PC against the graded
1218-1224 drafts (see fix8-siggate-selftest.py beside this file).

fix9 (2026-10-20, Joe, reliability mandate - the trial-burn gate
autopsy): the 2026-10-19 trial burn completed ZERO cards in 3+ hours.
Grading the failures (1245's check.md read in full) showed the gate
itself failing every draft on artifacts, not defects: (1) the gate
demanded a '[PROVISIONAL]' marker that NO stage prompt asks the
drafter to write and nothing in this file stamps - a condition with
no producer, removed; (2) _np_promised_sections harvested the SPEC's
own body headers (THE WORK / MUST NOT / ACCEPTANCE) and demanded
them as sections inside the draft - the fix7 scaffolding bug one
level deeper; sections now come ONLY from the plan's SECTIONS list,
which is the deliverable's own promise, and a plan that promises no
sections fails nothing; (3) _np_plan_interfaces scanned every plan
line for signature shapes, so ordinary prose ending in 'word ('
committed the draft to define functions named 'value' and
'internally' - line extraction now reads ONLY the plan's INTERFACES
block (plus backticked spans anywhere, which are deliberate markup);
(4) spec signature shorthand with elided parameters ('Vec2 origin...')
produced a literal '...' parameter type no expanded draft could ever
match - an elided parameter list now reads as UNSPECIFIED, the same
treatment bare parameter names already got, so shape comparison is
skipped for that contract instead of failed. Real defects the gate
caught during the burn (missing bodies, undeclared calls, wrong
shapes on fully-stated contracts) are untouched and still fail.
Also in fix9, per Cory's per-draft token accounting: every notepad
task's check.md now ends with a Tokens section - streamed output
chunks (~tokens) and estimated prompt tokens per stage (plan / scan /
draft / check+repair) with a task total. Instrumentation only: no
stage prompt, budget, or gate outcome changes. Known limits left
for later trials, recorded honestly rather than silently: the
promised-sections extractor recognises '#' plan headings only, so
for numbered plan headings (the 1245 plan's format) it extracts
nothing and the pass-note entry applies - plan sections were never
extracted for numbered plans in fix2-fix8 either, and the interface
definition checks carry the anti-skip weight for code drafts; and
the signature extractor can miss a definition that follows an
#include line in the same fence set (declarations still register).
Seat model and the 32768 trial context are unchanged (one variable
per trial).

fix10 (2026-10-20, Joe - Cory approved the revised supervisor
revisions; source proposal by Qwen web, reviewed and cut down by
Joe): TWO changes. (1) LLM_CONTEXT 32768 -> 16384: the 32K trial
(Oct 19) was never ruled permanent; 16384 is the design point the
controlled-request rule sized every stage cap for, and the seat
exam ran there. 32768 remains a manual one-off override for a rare
massive spec - edit the line back for that run only. (2) Spec-size
intake flag (log-only): parse_task warns ONCE per stem per run
when a card's spec estimates over NP_SPEC_PLAN_TOKENS (3600, the
plan stage's head cap), naming the card and size in STATUS.md -
the trim was silent; splitting a card stays Cory's call, nothing
is rejected. Deliberately NOT in fix10: the pasted proposal's cap
cuts (draft spec 2000 / plan 2200 / note 650 stand), its
plan-length rejection (plan generation is already capped at 3000,
so the check could never fire), and its KV-spill endpoint monitor
(endpoint unverified; lms ps is the house mechanism).
Committed-interfaces injection is the next single change AFTER
this build's baseline burn. The two gate limits recorded under
fix9 stay parked for later trials.

fix11 (2026-10-20, Joe - the fix9/fix10 burn autopsy; Cory's order
to build it): the burns completed 1 card in 12 attempts. Reading
the refused drafts against their check.md files showed 18 of 20
headline gate failures were EXTRACTION artifacts in the signature
layer, not draft defects - and 1222/1223/1256 carried fail sets
byte-identical before and after repair, i.e. unfixable by any
draft. fix11 repairs the extraction, one mechanism per evidenced
case, all in the signature layer and the interface check:
(1) prototype regexes now tolerate ONE level of nested parens in
a parameter list - std::function<bool(...)> parameters made whole
definitions invisible (1256 RegistryValidate), and constructor-
style variable declarations 'std::vector<float> afterHeights(
s.touchedIndices.size())' read as undeclared calls (1255);
(2) draft prototype extraction blanks preprocessor lines and
string/char literal contents (length-preserving) before scanning -
a match starting inside '#include' swallowed the declaration
after it (1222's extern EngineRender; this is also the parked
fix9 limit about definitions after #include lines, promoted by
tonight's evidence), and 'throw std::runtime_error("...")' lines
registered as declarations because the trimmed return span read
'std::' as a type - draft-side matches now require EVERY token of
the raw return span to be type-like;
(3) _np_sig_ret_trim drops a trailing scope token ('int
AssetRegistry::') before trimming - out-of-line Class:: definitions
lost their return types wholesale (1256: every method mismatched);
(4) spec-contract hygiene: a trimmed return span containing a bare
':' is prose, not a type (1223's 'Otherwise:' contract), and a
multi-token parameter with no type signal anywhere is prose, so
its shape reads UNSPECIFIED instead of a garbage type;
(5) header credits generalised: <windows.h> now credits a curated
Win32 core set the same way fix9 credited <cmath> - include-gated,
never unconditional (1222's CreateEvent/WaitForSingleObject/
CloseHandle);
(6) TODO-assumption reading follows comment BLOCKS (a TODO line
plus the comment lines under it - 1223's seam list lives there),
and the interface check credits a plan-promised name that the
draft DECLARES and TODO-marks as an assumed seam: consumed
siblings are forbidden to this card by house rule, so demanding
their bodies failed every seam-using draft. The credit is narrow:
declared AND TODO-marked, and it reports as a named PASS so the
grader sees every credited seam. Parameter names of registered
prototypes (incl. std::function parameters) are accounted in the
call scan (1256's meshExists; 1255's onRegionChanged).
NOT changed: any stage prompt, any cap, the context, the gate's
teeth - a truly undeclared call, a missing body for an owned
interface, and a wrong shape on a stated contract all still fail,
and tonight's real defects (1255's undeclared BrushFalloff /
UndoPush calls; 1256's RegistryValidate definition stranded
outside its code fence) still fail under fix11 by design. The
corpus replay also corrected two of our own earlier readings:
1245's 'genuine' Dot failure was this same family (the draft
defines Dot; the old extractor could not see the definition),
and 1223's HostSwapchain was never in the runtime plan's
interface list - it surfaced only when a hand replay fed the
gate the filed plan's scan-corrections tail. Proven by
fix11-selftest.py against tonight's actual refused drafts,
plans and cards.

fix12 (2026-10-20, Joe - the two leftover nits from the fix11
burn's 1316 autopsy, under Cory's reliability mandate): the gate
counted 'float(...)' functional casts and the 'new' operator as
undeclared calls. One mechanism, call accounting only: primitive
and known type names (the existing _NP_SIG_TYPE_WORDS set) plus
'new'/'delete' are not calls, and a name directly following the
'new' keyword is a type being constructed. Nothing else changes -
no prompt, cap, context or other gate rule - and a truly invented
call still fails. Proven by fix12-nits-test.py (baseline parity
on the 1245 replay and the 1222/1223/1255/1256 corpus, both nits
reproduced under fix11 and cleared under this build, teeth) and
by fix12-fullsuite.py (the full fix11 selftest suite, unmodified
except that its candidate load points at this build - ALL PASS).
NOT deployed while the fix11 burn is running; it swaps in at a
stop window like every build.

fix13 (2026-10-20, Joe - built at Cory's word during his pause of
the fix11 burn; evidence base: the gate reports of the afternoon's
ten M-series stems, tallied in failures-20261020/FAILURE-TALLY.md).
Four changes, each aimed at a measured failure class:
(1) CREW SEATS (Cory's design: "like the experts but different
actual agents - I mean different models"). The notepad stage
groups run on different models - RESEARCH (plan + scan) on
qwen3.6-35b-a3b, CODE (draft) on the coder seat, PROOF (model
check + repair) on openai/gpt-oss-20b - seated by ensure_seat()
at each stage boundary inside _draft_notepad. A seat that fails
to load never kills a card: the stage falls back to
ensure_llm()'s model and the substitution is logged loudly, so
the trial (crew vs the old one-model pipeline; graded defect
count is the score) is never silently poisoned. The seats
actually used are recorded in check.md's token section.
(2) REGRESSION GUARD: if a repair pass leaves the structural
gate WORSE than the draft it was handed (more failing entries),
the repaired text is discarded and the original draft is what
gets judged. The tally's worst case: 1328's draft had exactly
one failing entry and its repair deleted five finished
interface definitions and unbalanced the fences.
(3) LIBC CREDIT: memcmp and the rest of the <cstring> family
join _NP_SIG_KNOWN_EXTERNALS beside memcpy/memset, where the
house already credits the C runtime unconditionally - memcmp
was flagged as a "silent invention" in 3 of the 10 tallied
reports. The <cmath> include-gate is NOT loosened: a draft
calling sqrtf/ceil with no include anywhere has a genuine
defect and still fails for it.
(4) '?' RE-ROLL: a draft part that comes back as a flood of
'?' characters (a generation collapse - whole chunks in 1324 /
1326 / 1329 / 1332) is re-asked once, same prompt, and the
less degenerate text is kept. One re-roll per part, logged.
NOT changed: stage prompts beyond the seating, caps, context,
the gate's other teeth. Proven by fix13-selftest.py (the fix11
suite unmodified, plus guard / libc / degenerate / seat tests).

fix14 (2026-10-20, Joe - at Cory's direction the same evening:
"I wanna make mine best at first drafts not put in billions of
question marks", and on the research: "you should have made it
small - and then the supervisor can tell them how to read it").
Three changes, all aimed at the FIRST draft; the cleanup stages
(guard, gate, repair) are untouched, and the standard draft
path's global LLM_MAX_TOKENS is NOT changed:
(1) WHOLE SPEC TO THE CODER - the draft stage read the spec
head-capped at 2000 tokens, so on a 10-11 KB card the tail
(acceptance detail, folded research) never reached the seat
writing the code. The draft cap is now NP_SPEC_DRAFT_TOKENS
(4600 - sized from the queue's measured maximum spec), and the
scan stage's spec cap rises from 1800 to the plan stage's, also
4600 since fix14.1.
(2) SMALLER PARTS - a notepad draft part could run 12,000
tokens in a single call. 1324's rejected draft shows the cost:
the first '?' flood starts ~5,400 chars into part 1, then
~12,000-char floods repeat part after part - 5 of 8 parts
near-solid '?'. Parts now cap at NP_DRAFT_PART_TOKENS (3500)
with up to NP_DRAFT_MAX_PARTS (12) stitched parts.
(3) POISON NEVER ENTERS THE STITCH - a part is cut at the
first run of NP_QMARK_RUN '?' characters (see
_np_collapse_cut), after the fix13 re-roll has had its chance;
what is cut never becomes the next part's tail, the state
note's input, or assembled text. A truncated part forces a
continuation even when the model stopped on its own, and a
part that is nothing but flood fails the stage loudly.
Plus RESEARCH BRIEFS: a card may carry a ## Research Brief
section - Joe's own distillation of the card's research file
into a small token package (the research is Joe's job, made
small before it ships; the brief, not the raw file, is what a
seat can hold). Every notepad stage shows the brief with
reading instructions (see _np_brief_block): its facts,
formulas and constants are researched and binding, the spec
stays the authority for interfaces and acceptance, and a
conflict is flagged, never silently resolved. Cards without a
brief run exactly as before. Proof: fix14-newtests.py plus the
fix11 suite pointed at this build.

fix14.1 (same evening, Joe's correction, owned in one line: the
first cut undershot): the restart log's own spec-size warnings
showed the biggest storm specs estimating 3,700-4,300 tokens at
this build's 3-chars/token measure - over the 3400 draft cap -
and the first authored brief (1326, ~728 tokens at the
4-char measure) estimates ~970, over its 900 cap, so its tail
would have been clipped by the very mechanism meant to deliver
it whole. NP_SPEC_PLAN_TOKENS and NP_SPEC_DRAFT_TOKENS are now
4600 and NP_BRIEF_TOKENS is 1100. Constants only; no mechanism
changed, and the tests gained the queue-maximum cases.
"""
import ctypes
import datetime
import json
import os
import pathlib
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

# ============================================================================= CONFIG
# Cory's machine (same values as Claude's build, verified 2026-10-12).
# DRIVE EDITION (fix4, Oct 16 2026): the operation moved to Google Drive
# (Dropbox filled up and stopped syncing). SP below = the Drive "ShadowPixel"
# folder on this PC, found by probing the known Drive-for-Desktop locations
# IN ORDER and adopting the first that EXISTS; the adopted base is logged at
# startup. If none exists, paths fall back to the first candidate and the
# missing-base state is visible in the log - never a silent Dropbox filing.
_DRIVE_CANDIDATES = [
    pathlib.Path(r"G:\\My Drive\\ShadowPixel"),
    pathlib.Path(r"G:\\ShadowPixel"),
    pathlib.Path(os.environ.get("USERPROFILE", str(pathlib.Path.home()))) / "Google Drive" / "ShadowPixel",
    pathlib.Path(os.environ.get("USERPROFILE", str(pathlib.Path.home()))) / "My Drive" / "ShadowPixel",
]
SP = next((c for c in _DRIVE_CANDIDATES if c.exists()), _DRIVE_CANDIDATES[0])
HERE = SP / "pc-launcher"
QUEUE = HERE / "queue"
WORK = HERE / "work"
MEDIA = HERE / "media"
CONTROL = HERE / "control"
if os.environ.get("SP_SELFTEST") == "1":  # throwaway queue, never the real one
    QUEUE, WORK, MEDIA, CONTROL = (HERE / "_selftest_joe" / n for n in ("queue", "work", "media", "control"))
PIDFILE = CONTROL / "supervisor_joe.pid"
PAUSEFILE = CONTROL / "pause_joe"
STATUS = SP / "sp-homework" / "STATUS.md"
TEST_BUILD = SP / "sp-build" / "msvc-ds2"
CTEST_BAT = SP / "sp-tools" / "ctest_shuffled.bat"
# Local Dropbox folder (for the sp-joe auto-copy of code/writing results).
# Cory's pipeline naming (2026-10-15): finished drafts land in JOE'S folder,
# Dropbox Shadowpixel/SP/sp-joe, where Joe reads and grades them. Drafts from
# before this switch sit in sp-media, which stays as their archive.
DROPBOX = pathlib.Path(os.environ.get("USERPROFILE", str(pathlib.Path.home()))) / "Dropbox"
SPJOE = SP / "sp-joe"  # Drive ShadowPixel/sp-joe (fix4, Oct 16 2026)

# LM Studio (local LLM, text tasks)
LMS = pathlib.Path(os.environ.get("USERPROFILE", str(pathlib.Path.home()))) / ".lmstudio" / "bin" / "lms.exe"
LLM_URL = "http://localhost:1234/v1/chat/completions"
# The drafting model, pinned to its EXACT installed key (Cory's call,
# 2026-10-15): the Qwen 27B uncensored build. The first run asked for the
# Gemma coder by name and LM Studio quietly served the "worker" identifier
# from this Qwen instead - the load check verifies the identifier label,
# not the weights, so the swap was invisible until Cory screenshotted
# Loaded Models. Pinning the exact key makes asked-for == loaded.
# (Oct 16 test swap: temporarily re-pinned to the Qwen2.5 Coder 14B -
# Cory's call, to pilot the patched supervisor and isolate the freeze
# variable. The 27B's key returns by restoring this line + LLM_ID.)
# (Oct 16 MoE pilot: re-pinned to Qwen3-Coder-30B-A3B-Instruct Q4_K_M -
# Cory's call. 10-task pilot in queue order, stems 753-762, graded by Joe
# against the 27B's standard before any seat change. The 27B keeps the
# drafting seat unless the pilot passes; restore = its key + ID here.)
# (Oct 16 MoE pilot RESULT: FAIL - 117 defects, 44 elision/fabrication
# across 9 of 10 stems. The 27B keeps the seat.)
# (Oct 16 Devstral pilot: re-pinned to Mistral's Devstral-Small-2-24B
# (bartowski GGUF, Q4_K_M) - Joe's pick of the widened bracket and the
# only candidate trained on executed, verified software work (Mistral +
# All Hands AI). Dense 24B: it pays the pool tax the nerkyor paid, but
# it is the honesty favorite. The GLM exam (784-793) is being graded in
# parallel; its verdict does not gate this run - Cory called the start.
# Same exam standard: next 10 code/writing tasks in queue order from
# 794, graded against Cory's bar (beat the incumbent's band, stop
# inventing). NOTE: for this repo the load key and the API identifier
# DIFFER by one character class - the key uses all hyphens, the
# identifier has an underscore after the publisher name. Both strings
# were read off Cory's LM Studio load-dialog screenshot
# (Oct 16, 17:20 EDT): the key from the "Remember settings for ..."
# line, the identifier from the dialog's API Identifier field. The
# supervisor matches the identifier label, so leave that field in the
# LM Studio load dialog exactly as it defaults. Speculative Decoding
# is Off for this model - it ships no MTP head; that is expected.)
# (Oct 16 NOTEPAD VARIANT: pinned back to the incumbent 27B for the
# notepad A/B - same model in both arms, so the harness is the only
# variable. RESET AT A/B LAUNCH from Cory's load-dialog screenshot: the
# Q4_K_P build of this model carries its OWN key/identifier pair; never
# derive them from the strings below or from any other quant's files.)
LLM_MODEL = "qwen3.8-27b-uncensored-hauhaucs-aggressive-mtp"
LLM_ID = "qwen3-coder-30b-a3b-instruct"  # seat model per the Oct 19 rotation exam (Cory's call): Qwen3-Coder-30B-A3B, first/tied-first under both graders, fastest and cheapest; exact key as read from the PC's own lms ls
LLM_CONTEXT = 16384              # house context length when the supervisor loads the seat model
LLM_CONTEXT = "16384"          # fix10 (Oct 20, 2026): restored design point. The 32768 trial
                               # (Oct 19, 21:01) was never ruled permanent; the controlled-
                               # request rule sized every stage cap for 16384 with head and
                               # foot room, and the rotation exam ran the seat there. 32768
                               # stays a manual one-off override for a rare massive spec:
                               # set this line back for that run only.
LLM_MAX_TOKENS = 12000         # per call; continuations stitch up to MAX_PARTS calls.
LLM_MAX_PARTS = 8              # a draft may use at most this many stitched parts.
# Liveness (Oct 16 night patch): streaming calls + watchdog + ticker.
LLM_IDLE_TIMEOUT = 120         # seconds with NO streamed token before a call is declared dead
TICK_SECONDS = 60              # ticker cadence: console line + NOW-WORKING.txt rewrite
NOW_WORKING = SPJOE / "NOW-WORKING.txt"  # live state in Dropbox SP/sp-joe (Cory's phone, Joe's watch)

# ComfyUI (images, textures) - official AMD portable build
# FIX5 (Oct 17, 2026): ComfyUI really lives on C: (Cory's screenshot) - the old
# E: constant is why image tasks parked "waiting for a checkpoint" while
# sd_xl_base_1.0 sat in the real folder since Oct 12. Probe, never assume:
# first existing candidate wins, and the choice is printed at startup.
_COMFY_CANDIDATES = [
    pathlib.Path(r"C:\sp-ai\comfyui\ComfyUI_windows_portable"),
    pathlib.Path(r"E:\sp-ai\comfyui\ComfyUI_windows_portable"),
]
COMFY_DIR = next((p for p in _COMFY_CANDIDATES if p.exists()), _COMFY_CANDIDATES[0])
print(f"[fix6] comfy={COMFY_DIR} exists={COMFY_DIR.exists()} | loads/unloads the seat model on demand (Cory, Oct 17) | comfy stuck-timer 15 min | comfy launch log: comfy-supervisor-log.txt", flush=True)
COMFY_URL = "http://127.0.0.1:8188"
COMFY_CHECKPOINTS = COMFY_DIR / "ComfyUI" / "models" / "checkpoints"
COMFY_OUTPUT = COMFY_DIR / "ComfyUI" / "output"

# Watcher behaviour
RESCAN_SECONDS = 60            # idle rescan period when nothing is runnable
RETRY_COOLDOWN = 600           # seconds before a failed task is tried again
MAX_ATTEMPTS = 3               # per task, per queue-file version (mtime)
COMFY_JOB_TIMEOUT = 900        # seconds before a ComfyUI job is declared stuck (Cory, Oct 17, 2026:
                               # ~15 min, then rotate to text work and come back to ComfyUI)

# House style + default negative (M6-PIPE-007: a task's own ## Negative wins).
STYLE = "painterly realism, game concept art, weathered, lived-in, muted natural palette"
DEFAULT_NEGATIVE = ("blurry, lowres, jpeg artifacts, watermark, text, signature, extra limbs, "
                    "deformed hands, bad anatomy, neon, oversaturated, plastic, 3d render, photo")


# ============================================================================= basics
def log(msg):
    tag = "selftest" if os.environ.get("SP_SELFTEST") == "1" else "week"
    line = f"- `{datetime.datetime.now():%Y-%m-%d %H:%M:%S}` [{tag}] {msg}"
    print(line, flush=True)
    try:
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        with STATUS.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass  # the console line above is the record if STATUS.md is locked


# ============================================================================= ticker
# The watcher REPORTS what it is doing every TICK_SECONDS: a console line
# (which also lands in STATUS.md via log()) plus a rewrite of Dropbox
# sp-joe\NOW-WORKING.txt. Cory reads the pipeline's live state from his
# phone; the file's mtime is a liveness signal on Joe's side. (Oct 16: the
# old build could sit silent for an hour on a dead model call and look
# exactly like a working one. Never again.)
_TICK = {"state": "starting", "task": "", "item": "", "part": 0, "parts": 0,
         "tokens": 0, "since": time.time(), "last_emit": 0.0}


def _mmss(seconds):
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def ticker(force=False, **kw):
    """Update the live-state record; emit a report when the cadence says so
    (or when forced). A state change restarts the in-state clock. Never
    raises: a ticker failure must not kill the watcher."""
    try:
        now = time.time()
        if "state" in kw and kw["state"] != _TICK["state"]:
            _TICK["since"] = now
            _TICK["tokens"] = 0
        _TICK.update({k: v for k, v in kw.items() if k in _TICK})
        if not force and now - _TICK["last_emit"] < TICK_SECONDS:
            return
        _TICK["last_emit"] = now
        health = "model loaded" if llm_loaded() else "model NOT loaded"
        line = (f"TICKER {_TICK['state']}"
                + (f" {_TICK['task']}" if _TICK["task"] else "")
                + (f"/{_TICK['item']}" if _TICK["item"] else "")
                + (f" part {_TICK['part']}/{_TICK['parts']}" if _TICK["parts"] else "")
                + (f" ~{_TICK['tokens']} tok this part" if _TICK["state"] == "working" else "")
                + f" | {_mmss(now - _TICK['since'])} in state | {health}"
                + f" | queue: {len(queue_files())} left")
        log(line)
        if SPJOE.exists():
            tmp = NOW_WORKING.with_suffix(".tmp")
            tmp.write_text(line + f"\nupdated {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n",
                           encoding="utf-8")
            os.replace(tmp, NOW_WORKING)
    except Exception:
        pass


# fix10: stems already given the oversized-spec warning this run -
# parse_task is called on every watcher scan, so the flag fires once.
_SPEC_WARNED = set()


def parse_task(path):
    """Queue file -> dict: header fields + EVERY ## section (lowercased keys).

    Claude's parser read only Spec/Prompt; this one also surfaces the
    optional ## Negative, ## Items and ## Size sections the newer task
    files carry.
    """
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    task = {"file": path, "stem": path.stem, "id": path.stem, "kind": "", "title": path.stem,
            "out": "", "spec": "", "prompt": ""}
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if m:
        for ln in m.group(1).splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                task[k.strip()] = v.strip()
    for m2 in re.finditer(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.S | re.M):
        task[m2.group(1).strip().lower()] = m2.group(2).strip()
    # fix10 (Rev2): oversized-spec intake flag. The plan stage reads the
    # spec head-capped at NP_SPEC_PLAN_TOKENS; a bigger spec trims
    # silently without this. Warn once per stem per run, naming the
    # card and its estimated size. Log-only: the task proceeds
    # untouched - splitting a card is Cory's call, never the loader's.
    if task["stem"] not in _SPEC_WARNED:
        _SPEC_WARNED.add(task["stem"])
        _spec_tok = _np_tokens(task.get("spec", ""))
        if _spec_tok > NP_SPEC_PLAN_TOKENS:
            log(f"{task['id']}: WARNING spec ~{_spec_tok} tok - plan stage "
                f"will head-trim at {NP_SPEC_PLAN_TOKENS} (oversized spec; "
                "flagging only, task proceeds)")
    return task


def queue_files():
    return sorted(QUEUE.glob("*.md"))


def out_dir(task):
    d = WORK / task["stem"] / "output"
    d.mkdir(parents=True, exist_ok=True)
    return d


def paused():
    return PAUSEFILE.exists()


def pid_alive(pid):
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"],
                           capture_output=True, text=True, timeout=30)
        return "sp_supervisor_joe.py" in r.stdout and " run" in r.stdout
    except Exception:
        return False


def running_pid():
    try:
        pid = int(PIDFILE.read_text().strip())
    except Exception:
        return None
    return pid if pid_alive(pid) else None


def keep_awake(on):
    """Stop Windows sleeping while work runs (released when we exit)."""
    try:
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:
        pass


# ============================================================================= GPU resources
def lms(*args, timeout=600):
    # encoding pinned: LM Studio's CLI emits UTF-8 (progress glyphs) that the
    # Windows default cp1252 codec cannot decode - with text=True and no
    # encoding, the subprocess reader thread dies with UnicodeDecodeError and
    # stdout can come back truncated (seen live 2026-10-15, first run).
    return subprocess.run([str(LMS), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


# Model loading, as revised by Cory (Oct 17, 2026, 02:18): "make sure it loads
# my models for me this time... and unloads them when it needs to." The
# supervisor ADOPTS any model the human has loaded by hand; when none is
# loaded it loads the seat model itself (LLM_ID) at the house context length.
# This supersedes the Oct 16, 2026 hands-off rule. The Oct 16 lesson still
# stands and is why this is safe: an identifier is never guessed - LLM_ID was
# read off Cory's own LM Studio load dialog (screenshot, Oct 17, 2026), where
# the load key and the API identifier are the same string.
# ACTIVE_LLM_ID is adopted from LM Studio's loaded list by ensure_llm() and is
# what API calls address.
ACTIVE_LLM_ID = LLM_ID


def loaded_llm_id():
    """Identifier of the LLM currently loaded in LM Studio, or None.
    Embedding models are skipped - they are not drafting models."""
    try:
        models = json.loads(lms("ps", "--json").stdout or "[]")
    except Exception:
        return None
    for m in models:
        ident = m.get("identifier") or ""
        if ident and "embed" not in ident:
            return ident
    return None


def llm_loaded():
    return loaded_llm_id() is not None


def llm_alive():
    """Does LM Studio's server answer at all? Distinct from a model being
    loaded: a dead server is an LM Studio problem, an unloaded model is a
    load problem - the log should say which one it found."""
    try:
        urllib.request.urlopen("http://localhost:1234/v1/models", timeout=5)
        return True
    except Exception:
        return False


def ensure_llm():
    """Make sure a drafting LLM is loaded in LM Studio, and adopt it.

    Order (Cory, Oct 17, 2026): adopt whatever the human already has loaded;
    if nothing is loaded, load the seat model (LLM_ID) ourselves at the house
    context length, then adopt it. The unload half of Cory's rule already
    lives in ensure_comfy() (it unloads the LLM before image work); this
    function is what brings the model back when text work comes around -
    one big model at a time on the 16 GB card."""
    global ACTIVE_LLM_ID
    lms("server", "start")
    ident = loaded_llm_id()
    if ident:
        if ident != ACTIVE_LLM_ID:
            log(f"using the model loaded in LM Studio: {ident}")
        ACTIVE_LLM_ID = ident
        return True
    if not llm_alive():
        log("ERROR: LM Studio server not answering on :1234 (is LM Studio open?) - no model can be reached")
        return False
    log(f"no LLM loaded - loading the seat model {LLM_ID} (context {LLM_CONTEXT}) ...")
    try:
        r = lms("load", LLM_ID, "--context-length", str(LLM_CONTEXT), "--yes", timeout=900)
        if r.returncode != 0:
            log(f"ERROR: seat model load failed: {(r.stderr or r.stdout or '').strip()[:300]}")
            return False
    except Exception as e:
        log(f"ERROR: seat model load failed: {e}")
        return False
    for _ in range(150):  # the CLI returns once loaded; this is belt-and-braces
        ident = loaded_llm_id()
        if ident:
            ACTIVE_LLM_ID = ident
            log(f"seat model loaded: {ident}")
            return True
        time.sleep(2)
    log("ERROR: seat model load did not register in LM Studio's loaded list")
    return False


# ---- fix13 crew seats (Oct 20, 2026, Cory's design: "like the experts
# but different actual agents - I mean different models"). The notepad
# pipeline's stage groups run on DIFFERENT models: RESEARCH (plan +
# scan) on the deep reader, CODE (draft) on the coding seat, PROOF
# (model check + repair) on a third family, so no stage is graded by
# the mind that produced it. Every API call addresses ACTIVE_LLM_ID
# at call time, so seating is: make LM Studio hold the wanted model,
# adopt it, run the stage group. Identifiers are the exact keys from
# the PC's own `lms ls` (Oct 19, 2026) - never guessed.
CREW_ENABLED = True
SEAT_RESEARCH_ID = "qwen3.6-35b-a3b"     # deep reader; briefs are small outputs
SEAT_CODE_ID = LLM_ID                    # qwen3-coder-30b-a3b-instruct, the exam's drafting seat
SEAT_PROOF_ID = "openai/gpt-oss-20b"     # third family: cold eyes for check + repair


def ensure_seat(want_id, role):
    """Seat `want_id` as the active model for one crew stage group and
    return the identifier actually seated. Already loaded -> adopt.
    Another model loaded -> unload all, then load the seat with the
    same proven call ensure_llm() uses. A seat that cannot be loaded
    NEVER kills the card: fall back to ensure_llm()'s model and log
    the substitution loudly - the crew trial grades the crew as
    seated, and a silent substitution would poison the measurement."""
    global ACTIVE_LLM_ID
    try:
        lms("server", "start")
        ident = loaded_llm_id()
        if ident == want_id:
            ACTIVE_LLM_ID = ident
            return ident
        if ident:
            log(f"crew: {role} seat wants {want_id}; unloading {ident} ...")
            try:
                lms("unload", "--all", timeout=300)
            except Exception as e:
                log(f"crew: unload before the {role} seat failed ({e}) - loading over it")
        log(f"crew: loading the {role} seat {want_id} (context {LLM_CONTEXT}) ...")
        r = lms("load", want_id, "--context-length", str(LLM_CONTEXT), "--yes", timeout=900)
        if r.returncode != 0:
            log(f"crew: ERROR {role} seat load failed: {(r.stderr or r.stdout or '').strip()[:300]}")
            return ACTIVE_LLM_ID if ensure_llm() else None
        for _ in range(150):  # the CLI returns once loaded; belt-and-braces, as ensure_llm
            ident = loaded_llm_id()
            if ident == want_id:
                ACTIVE_LLM_ID = ident
                log(f"crew: {role} seat loaded: {ident}")
                return ident
            if ident:  # LM Studio registered something else - adopt reality, say so
                ACTIVE_LLM_ID = ident
                log(f"crew: WARNING {role} seat wanted {want_id} but LM Studio "
                    f"registered {ident} - the stage runs on it")
                return ident
            time.sleep(2)
        log(f"crew: ERROR {role} seat load did not register - falling back")
        return ACTIVE_LLM_ID if ensure_llm() else None
    except Exception as e:
        log(f"crew: ERROR seating the {role} model ({e}) - falling back to ensure_llm()")
        return ACTIVE_LLM_ID if ensure_llm() else None


def comfy_up():
    try:
        urllib.request.urlopen(COMFY_URL + "/system_stats", timeout=3)
        return True
    except Exception:
        return False


def checkpoint():
    for p in sorted(COMFY_CHECKPOINTS.glob("*.safetensors")):
        return p.name
    return None


def ensure_comfy():
    if llm_loaded():
        lms("unload", "--all")
    if comfy_up():
        return True
    log("starting ComfyUI ...")
    # fix6: ComfyUI's own output goes to a log in this folder (Drive-synced),
    # so a launch that dies on startup is visible from anywhere. Under fix5
    # the windowless launch swallowed the crash, and a dead start looked like
    # a working one (the Oct 17 multi-GPU crash hid exactly this way).
    try:
        comfy_log = open(HERE / "comfy-supervisor-log.txt", "a", encoding="utf-8", errors="replace")
        comfy_log.write(f"\n===== ComfyUI launch {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
        comfy_log.flush()
    except Exception:
        comfy_log = None
    subprocess.Popen([str(COMFY_DIR / "python_embeded" / "python.exe"), "-s", "ComfyUI\\main.py",
                      "--windows-standalone-build", "--disable-auto-launch"], cwd=str(COMFY_DIR),
                     stdout=comfy_log, stderr=subprocess.STDOUT if comfy_log else None,
                     creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
    for _ in range(180):
        if comfy_up():
            log("ComfyUI is up")
            return True
        time.sleep(2)
    log("ERROR: ComfyUI did not start within 6 minutes")
    return False


def free_comfy():
    if comfy_up():
        try:
            req = urllib.request.Request(COMFY_URL + "/free", data=b'{"unload_models":true,"free_memory":true}',
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=30)
        except Exception:
            pass


def stop_comfy_process():
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*ComfyUI*main.py*' } | "
                    "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"], capture_output=True, timeout=60)


def free_gpu():
    try:
        lms("unload", "--all")
    except Exception:
        pass
    free_comfy()
    stop_comfy_process()


# ============================================================================= local LLM
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>(.*?)</think\s*>",
                             re.IGNORECASE | re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)


def _np_delta_channels(delta):
    """Split one streamed chat delta into its answer and reasoning text.

    Cory's notepad law requires the PLAN/NOTE/CHECK stages to receive the
    words the model actually produced. The Oct 16 live run showed why both
    channels matter: the hybrid-thinking Qwen could generate a full plan in
    delta.reasoning_content while delta.content stayed empty, so collecting
    only content made a successful generation look like no reply at all.
    """
    delta = delta or {}
    return delta.get("content") or "", delta.get("reasoning_content") or ""


def _np_visible_content(content):
    """The deliverable-bearing part of a content channel: the text with
    complete inline <think> blocks and stray think tags removed. The
    notepad DRAFT and REPAIR stages assemble answers from this ONLY
    (fix2 fix 1) - reasoning, from either channel, is deliberation and
    belongs in the paper trail, never in answer.md."""
    return _THINK_TAG_RE.sub("", _THINK_BLOCK_RE.sub("", content or ""))


def _np_resolve_stream_text(content, reasoning):
    """Choose the text an llm_call returns after a stream ends.

    Visible content wins, with complete inline <think> blocks removed. If
    no visible content arrived, fall back to the reasoning channel (think
    tags stripped); if that channel is also empty, use the text from any
    inline think blocks in the content channel rather than discarding it.
    """
    content = content or ""
    reasoning = reasoning or ""
    visible = _np_visible_content(content)
    if visible.strip():
        return visible
    if reasoning.strip():
        return _THINK_TAG_RE.sub("", reasoning)
    return "".join(_THINK_BLOCK_RE.findall(content))


# fix9: per-task token accounting for check.md. The streamed-chunk
# count in llm_call_split was previously shown on the live ticker and
# thrown away; now every call also accumulates it here (output chunks
# ~ output tokens), with the prompt size estimated by _np_tokens.
# _draft_notepad resets the counters per task, snapshots them per
# stage, and files the table in check.md. Estimates, labeled as such
# wherever they are reported - never exact API usage figures.
_NP_TOK = {"prompt": 0, "out": 0}


def _np_tok_reset():
    _NP_TOK["prompt"] = 0
    _NP_TOK["out"] = 0


def _np_tok_snap():
    return dict(_NP_TOK)


def _np_tok_add(messages, ntok):
    _NP_TOK["out"] += ntok
    _NP_TOK["prompt"] += sum(
        _np_tokens(m.get("content", "") or "") for m in messages)


_SAMPLER_LOGGED = set()   # fix15: model ids whose sampler line has been logged


def llm_call_split(messages, max_tokens):
    """One chat completion, STREAMED, with the two output channels kept
    SEPARATE. Returns (content_text, reasoning_text, finish_reason).

    Streaming is the watchdog: every token that arrives resets the idle
    timer, and if NO token arrives for LLM_IDLE_TIMEOUT seconds the call
    aborts with a WATCHDOG TimeoutError - the attempt is logged, the task
    takes the normal cooldown path, and the watcher lives to work the rest
    of the queue. (The old build made one blocking call with a 3600s
    timeout: on 2026-10-16 LM Studio died mid-call and the watcher sat
    silent for an hour, looking exactly like it was working.)

    The channels are returned apart (fix2 fix 1) because the notepad
    DRAFT and REPAIR stages may assemble a deliverable ONLY from the
    content channel; llm_call() below keeps the base build's merged
    resolution for every other caller."""
    body = {"model": ACTIVE_LLM_ID, "temperature": 0.2, "max_tokens": max_tokens,
            "messages": messages, "stream": True}
    if ACTIVE_LLM_ID not in _SAMPLER_LOGGED:
        # fix15 sampler forensic: the exact decoding parameters this
        # supervisor sends, logged once per model per run - so a
        # future '?' flood or drift question starts from the recorded
        # settings instead of from memory (panel homework, Oct 21).
        _SAMPLER_LOGGED.add(ACTIVE_LLM_ID)
        log(f"sampler (fix15, once per model): model={ACTIVE_LLM_ID} "
            f"temperature={body['temperature']} max_tokens={max_tokens} "
            "stream=True repetition_penalty=(not sent - server default)")
    req = urllib.request.Request(LLM_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    text_parts, reasoning_parts, finish, ntok = [], [], "", 0
    try:
        with urllib.request.urlopen(req, timeout=LLM_IDLE_TIMEOUT) as resp:
            for raw in resp:  # the socket timeout applies to every read
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    evt = json.loads(data)
                except Exception:
                    continue
                ch = (evt.get("choices") or [{}])[0]
                # Reasoning chunks are real model output too: collect them
                # for the empty-content fallback and count them as stream
                # activity, so a thinking model is not mistaken for a hung
                # one and the watchdog/liveness ticker sees its progress.
                content_delta, reasoning_delta = _np_delta_channels(ch.get("delta"))
                if content_delta:
                    text_parts.append(content_delta)
                if reasoning_delta:
                    reasoning_parts.append(reasoning_delta)
                if content_delta or reasoning_delta:
                    ntok += 1  # streamed chunks ~ tokens; close enough for a liveness ticker
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                ticker(tokens=ntok)
    except (TimeoutError, socket.timeout) as e:
        _np_tok_add(messages, ntok)   # partial output still cost tokens
        raise TimeoutError(
            f"WATCHDOG: no tokens from the model for {LLM_IDLE_TIMEOUT}s - call aborted "
            f"(LM Studio presumed dead or hung)") from e
    _np_tok_add(messages, ntok)
    return "".join(text_parts), "".join(reasoning_parts), finish


def llm_call(messages, max_tokens):
    """One chat completion, STREAMED. Returns (text, finish_reason) with
    the text resolved exactly as the base build always resolved it:
    visible content wins, the reasoning channel is the fallback. Callers
    that must know WHICH channel spoke (the notepad draft/repair stages)
    use llm_call_split() instead."""
    content, reasoning, finish = llm_call_split(messages, max_tokens)
    return _np_resolve_stream_text(content, reasoning), finish


def llm(system, user, max_tokens=LLM_MAX_TOKENS, max_parts=LLM_MAX_PARTS,
        contract_block=""):
    """A full reply, stitched across continuations when the model hits the
    per-call token cap. Each part after the first is asked to continue
    EXACTLY where the text stopped, with no recap - the parts are simply
    concatenated, so a long code draft arrives whole instead of truncated.
    Returns (text, parts_used).

    fix15: contract_block, when given, is re-injected VERBATIM into
    every continuation instruction - the panel consensus (Gemini /
    ChatGPT / Grok / Perplexity, Oct 21) and Cory's parked Revision 3:
    the exact contract must be in view at every generation boundary,
    not remembered from the first call. Default "" keeps every other
    caller's messages byte-identical to before."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text, parts = "", 0
    while parts < max_parts:
        ticker(state="working", part=parts + 1, parts=max_parts, tokens=0, force=True)
        chunk, why = llm_call(messages, max_tokens)
        text += chunk
        parts += 1
        if _np_degenerate(chunk):
            # fix15 flood forensic (LOG ONLY - behavior unchanged):
            # which model, which part, fresh reply or continuation -
            # so the '?' failure class gets attributed from data
            # instead of guessed at (ChatGPT's GBNF/Harmony lead is
            # one hypothesis this log can confirm or kill).
            log(f"flood forensic: degenerate chunk model={ACTIVE_LLM_ID} "
                f"part={parts} continuation={parts > 1} "
                f"qmark_ratio={_np_qmark_ratio(chunk):.2f}")
        if why != "length":
            break
        cont = ("Continue exactly where you stopped. Do not repeat, recap, "
                "or restart anything - pick up mid-sentence or mid-code-block "
                "and carry on to the end.")
        if contract_block:
            cont += "\n\n" + contract_block.rstrip()
        messages = messages + [
            {"role": "assistant", "content": chunk},
            {"role": "user", "content": cont},
        ]
    return text, parts


# ============================================================================= ComfyUI
def comfy_txt2img(positive, negative, width, height, prefix, seed, steps=30):
    """Queue one SDXL txt2img job; wait; return the saved image paths."""
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint()}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
                                                   "latent_image": ["4", 0], "seed": seed, "steps": steps, "cfg": 6.5,
                                                   "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": prefix}},
    }
    req = urllib.request.Request(COMFY_URL + "/prompt", data=json.dumps({"prompt": wf}).encode(),
                                 headers={"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req, timeout=60))["prompt_id"]
    for _ in range(COMFY_JOB_TIMEOUT // 2):  # poll every 2s up to the stuck limit
        time.sleep(2)
        h = json.load(urllib.request.urlopen(f"{COMFY_URL}/history/{pid}", timeout=30))
        if pid in h:
            imgs = []
            for node in h[pid].get("outputs", {}).values():
                for im in node.get("images", []):
                    imgs.append(COMFY_OUTPUT / im.get("subfolder", "") / im["filename"])
            return imgs
    # Cory's 15-minute rule (Oct 17, 2026): a ComfyUI job stuck this long is
    # declared stuck instead of eating an hour. Stopping the ComfyUI process
    # makes the next image attempt relaunch it fresh; the failed item cools
    # down, the queue rotates to text work (ensure_llm reloads the seat
    # model), and the image task retries when its cooldown ends - stuck ->
    # load the normal model -> run the text tasks -> back to ComfyUI.
    log(f"STUCK: ComfyUI job {pid} passed {COMFY_JOB_TIMEOUT // 60} min - stopping ComfyUI; "
        "it relaunches fresh on the next image task while text work proceeds")
    stop_comfy_process()
    raise TimeoutError(f"ComfyUI job stuck past {COMFY_JOB_TIMEOUT // 60} minutes")


# ============================================================================= task runners
# A runner: items(task) -> item names (frozen into work\<task>\plan.txt on first run),
#           do(task, item) -> True when the item's files are in out_dir(task).

# ---- text: one stitched answer per task (the code/doc draft workhorse)
def text_items(task):
    return ["answer"]


# The base draft CHAT_ROLE_MARKER, as ONE literal shared by the base path and
# the notepad path, so both give the model the exact same instruction the
# base build always gave (Cory's documentation law rides in it).
_TEXT_SYSTEM = ("Follow the spec exactly. Markdown only. "
                # Exam finding (Oct 19, 2026, rotation exam E1-E7): the
                # field's #1 defect (25 instances across 3 models) was
                # shape drift - free-function contracts restated as class
                # methods or namespaced functions. This sentence is the
                # counter-instruction; re-measure on the next burn.
                "Implement every function the task lists as a free "
                "function with EXACTLY the declared signature - never "
                "wrap listed functions in a class, struct, or namespace "
                "the task does not name. "
                "Document the code FULLY with comments inside the code itself: "
                "explain what every function, struct/class, field, and "
                "non-obvious block does and why, so a human can read, "
                "understand, and edit this code later without the spec. "
                # Cory, Oct 16, 2026: the drafter is told the truth about its
                # audience - its work is reviewed, and it should write like it.
                "Your work will be reviewed line by line by two other AIs "
                "and a human before any of it is used. They check that every "
                "function and mechanism you describe actually exists in your "
                "draft with a real body, that failures are reported as "
                "failures, and that no number appears that you did not "
                "derive. Stubs, elisions, and invented details are caught "
                "and counted against the draft. Write only what is real "
                "and complete.")


def _draft_base(task):
    """TODAY'S standard drafting behavior, unchanged from the base build:
    one stitched llm() draft from spec + task prompt, filed as answer.md.
    The notepad path falls back to this whenever a stage fails early."""
    if not ensure_llm():
        return False
    # Cory's documentation law (2026-10-15) rides in the CHAT_ROLE_MARKER so it
    # covers every queued task without editing hundreds of task files:
    # all code - his drafts, Joe's, Claude's - is documented fully, in the
    # code itself, so a human can come back and edit it later.
    # fix15: the fallback draft carries the card's CONTRACT too - a
    # card that fell out of the pipeline gets the same contract-in-view
    # treatment as one that stayed in it.
    _cblock = _np_contract_block(task)
    text, parts = llm(_TEXT_SYSTEM,
                      f"SPEC:\n{task['spec']}\n\n"
                      + (_cblock if _cblock else "")
                      + f"TASK:\n{task['prompt']}",
                      contract_block=_cblock)
    (out_dir(task) / "answer.md").write_text(text, encoding="utf-8")
    if parts > 1:
        log(f"{task['id']}: answer stitched from {parts} parts (token cap hit)")
    return True


# =============================================================================
# NOTEPAD PIPELINE (variant addition - text runner only)
# Cory's loop (2026-10-16): think on paper (PLAN) -> scan the thinking
# (SCAN) -> write the code (DRAFT parts carrying the plan, the scan
# corrections, and a running STATE NOTE) -> check the code against the
# thinking (CHECK: mechanical first, then a chunked model check) -> ship
# or repair once (REPAIR). plan.md and check.md file beside answer.md as
# the paper trail. FIX2: the mechanical check is the COMPLETION GATE -
# the answer is filed only when the gate passes, so a failure in the
# check/repair plumbing can and does block a bad answer (that is the
# point); a failure filing the trail files themselves still never does.
#
# WINDOW BUDGET (ctx 8192, the base's stitch discipline): the base never
# truncates its prompts, so every notepad prompt is assembled from capped
# components - the caps below are worst-case guardrails in estimated
# tokens (conservative ~3 chars/token for code), sized so spec + plan +
# note + tail + the call's own generation cap stay inside the window.
# Typical queue specs sit far under the caps.
NP_PLAN_MAX_TOKENS = 3000      # PLAN call generation cap (plan: ~3,000)
NP_SCAN_MAX_TOKENS = 1200      # SCAN call generation cap
NP_NOTE_MAX_TOKENS = 700       # NOTE call generation cap (plan: ~700)
NP_CHECK_MAX_TOKENS = 3000     # model CHECK generation cap, per chunk (fix7: was 1200 - a reasoning model was capped mid-thought before its verdict reached the content channel)
NP_CHECK_CALL_TRIES = 3        # fix7: total tries per chunk check (1 + 2 retries with a format reminder) before the stage fails the card
NP_REPAIR_MAX_TOKENS = 3500    # REPAIR generation cap, per affected chunk
NP_CHUNK_TOKENS = 2100         # draft chunk size for the model check
NP_MAX_CHECK_CHUNKS = 12       # bound the check's runtime on huge drafts
NP_SPEC_PLAN_TOKENS = 4600     # fix10: the plan stage's spec head cap (used in _np_plan);
                               # parse_task warns once per stem when a spec estimates
                               # larger - the trim must be visible, never silent.
                               # fix14.1: raised 3600 -> 4600 (see the fix14.1 note
                               # in the build history above).

NP_SPEC_DRAFT_TOKENS = 4600    # fix14: the draft stage's spec cap - sized from the
                               # queue's measured maximum (~4,300 tok at this build's
                               # 3-chars/token estimate; fix14.1 raised the first cut
                               # of 3400, which the biggest storm specs still
                               # overflowed) so every queued spec reaches the coder
                               # WHOLE (fix13 capped it at 2000).
NP_DRAFT_PART_TOKENS = 3500    # fix14: per-part generation cap for the notepad draft
                               # (was the global 12000 - the chamber '?' floods grew
                               # in). Cory's Oct 19 controlled-request rule set 3500;
                               # it is now applied to the constant it governed.
NP_DRAFT_MAX_PARTS = 12        # fix14: more, smaller parts (was LLM_MAX_PARTS 8).
NP_BRIEF_TOKENS = 1100         # fix14: cap for a card's ## Research Brief - Joe's
                               # compressed research package (authored <= ~700 by the
                               # 4-chars/token measure, ~970 at this build's 3-char
                               # measure; the cap guards a brief that was not made
                               # small, it must never clip an in-budget brief -
                               # fix14.1 raised the first cut of 900 for exactly
                               # that reason).
NP_QMARK_RUN = 24              # fix14: a run of this many '?' in a draft part is a
                               # generation collapse, not code - the part is cut
                               # where the run starts (see _np_collapse_cut).
_NP_CHARS_PER_TOKEN = 3        # conservative estimate: code ~3 chars/token


def _np_qmark_ratio(text):
    """Fraction of '?' among non-whitespace characters. Healthy code
    sits near zero (the odd ternary or nullable marker); a collapsed
    generation is mostly '?'."""
    ns = [c for c in text if not c.isspace()]
    if not ns:
        return 0.0
    return sum(1 for c in ns if c == "?") / len(ns)


def _np_degenerate(text):
    """fix13: is this draft part a '?' flood - a generation collapse
    rather than draft text? Long enough to judge, and more than a
    third question marks. (Oct 20 tally: whole chunks of 1324 /
    1326 / 1329 / 1332 came back this way, in the places the
    implementations belonged.)"""
    ns = sum(1 for c in text if not c.isspace())
    return ns >= 200 and _np_qmark_ratio(text) > 0.35


def _np_tokens(s):
    """Rough token estimate used ONLY for window budgeting."""
    return len(s) // _NP_CHARS_PER_TOKEN + 1


def _np_cap(s, token_cap):
    """Truncate s to about token_cap tokens, keeping the head."""
    if _np_tokens(s) <= token_cap:
        return s
    keep = max(0, token_cap * _NP_CHARS_PER_TOKEN - 48)
    return s[:keep] + "\n[... truncated to fit the context window ...]"


def _np_cap_tail(s, token_cap):
    """Truncate s to about token_cap tokens, keeping the TAIL (freshest)."""
    if _np_tokens(s) <= token_cap:
        return s
    keep = max(0, token_cap * _NP_CHARS_PER_TOKEN - 56)
    return "[... earlier text truncated to fit the context window ...]\n" + s[len(s) - keep:]


def _np_excerpt(s, token_cap):
    """Head + tail excerpt of a long draft part, for the NOTE call: the
    head carries the part's opening sections, the tail where it stopped."""
    if _np_tokens(s) <= token_cap:
        return s
    return (_np_cap(s, token_cap // 4)
            + "\n[... middle omitted for the notepad summary ...]\n"
            + _np_cap_tail(s, token_cap - token_cap // 4))


def _np_call(system, user, max_tokens):
    """One non-stitched completion for a notepad stage (same [system,
    user] message shape and streaming watchdog as the base's llm_call).
    Returns the stripped text, possibly empty. Raises on transport or
    watchdog errors; callers treat any raise as that stage failing."""
    text, _why = llm_call([{"role": "system", "content": system},
                           {"role": "user", "content": user}], max_tokens)
    return text.strip()


def _np_call_split(system, user, max_tokens):
    """One non-stitched completion returning (visible_content, reasoning)
    with the channels kept apart. The DRAFT and REPAIR stages use this:
    only visible_content may enter a deliverable; the reasoning is
    returned so it can be filed in the paper trail instead (fix2 fix 1)."""
    content, reasoning, _why = llm_call_split(
        [{"role": "system", "content": system},
         {"role": "user", "content": user}], max_tokens)
    return _np_visible_content(content), reasoning


def _np_brief(task):
    """fix14: the card's RESEARCH BRIEF - Joe's distillation of the
    card's research file into a small token package, carried in the
    card itself as a ## Research Brief section (parse_task surfaces
    every ## section, so no new plumbing). '' when the card carries
    none: older cards simply run without the block."""
    for key in ("research brief", "brief"):
        text = (task.get(key) or "").strip()
        if text:
            return text
    return ""


def _np_brief_block(task):
    """fix14: the brief framed for a seat, with its reading
    instructions (Cory, 2026-10-20: "the supervisor can tell them
    how to read it"). Empty string when the card carries no brief,
    so prompts for unbriefed cards stay exactly as they were."""
    brief = _np_brief(task)
    if not brief:
        return ""
    return ("RESEARCH BRIEF (Joe's distillation of this card's "
            "research, compressed to the load-bearing facts - HOW TO "
            "READ IT: its formulas, constants and pitfalls are "
            "researched fact, each labeled published (with source) "
            "or house tuning; let it settle anything the spec leaves "
            "open. The SPEC stays the authority for interfaces, "
            "signatures and acceptance; if brief and spec conflict, "
            "follow the spec and flag the conflict):\n"
            + _np_cap(brief, NP_BRIEF_TOKENS) + "\n\n")


NP_CONTRACT_TOKENS = 1100      # fix15: cap for a card's ## Contract -
                               # same guard size as the Research Brief.
NP_CONTRACT_INJECTION = True   # fix15: the E1 experiment's control arm
                               # is this switch flipped in a COPY of the
                               # supervisor; production runs it on.
NP_NOTEPAD_DRAFT = False       # fix15 (Cory's call, Oct 21, 2026 - "if
                               # notebook isn't keeping up we should
                               # pull it out"): the notepad part-drafter
                               # is OFF. The pipeline still plans, scans,
                               # checks, repairs and gates exactly as
                               # before; only the drafting stage changed,
                               # to _np_draft_standard.


def _np_contract(task):
    """fix15: the card's CONTRACT - the verbatim interface block Joe
    extracts from the card's own Spec when the card is authored:
    exact declarations, formulas with their provenance labels,
    MUST-NOTs and numeric acceptance checks, and NOTHING else (no
    prose, no paraphrase). parse_task surfaces it from the card's
    ## Contract section with no new plumbing. '' when the card
    carries none: such cards draft exactly as they did before."""
    return (task.get("contract") or "").strip()


def _np_contract_block(task):
    """fix15: the contract framed for a seat - copied mechanically
    from the card, word for word, with its authority instruction.
    This is Revision 3 (parked Oct 20) built at last, and the one
    lever all four outside reviews (Gemini, ChatGPT, Grok,
    Perplexity, Oct 21) converged on: shape drift is fought by
    keeping the exact contract IN VIEW at every generation boundary,
    re-injected verbatim - never by asking a model to remember or
    reconstruct it. Empty when the card has no contract or the E1
    switch is off, so those prompts stay byte-identical to fix14.1."""
    if not NP_CONTRACT_INJECTION:
        return ""
    contract = _np_contract(task)
    if not contract:
        return ""
    return ("CONTRACT - VERBATIM FROM THE SPEC (copied mechanically, "
            "word for word: these declarations, formulas, constants "
            "and rules are requirements to reproduce EXACTLY - never "
            "reinterpret, rename, or improve them. If anything else "
            "you have read conflicts with this block, this block "
            "wins):\n"
            + _np_cap(contract, NP_CONTRACT_TOKENS) + "\n\n")


_QMARK_RUN_RE = re.compile(r"\?{%d,}" % NP_QMARK_RUN)


def _np_collapse_cut(text):
    """fix14: the index where a '?' collapse run starts in a draft
    part, or -1. A run of NP_QMARK_RUN question marks is a
    generation collapse, never code (1324's rejected draft carried
    five ~12,000-char floods in 84,000 chars)."""
    m = _QMARK_RUN_RE.search(text)
    return m.start() if m else -1


# ---- stage 1: PLAN (think on paper; NO code)
def _np_plan(task):
    user = (f"SPEC:\n{_np_cap(task['spec'], NP_SPEC_PLAN_TOKENS)}\n\n"
            f"{_np_brief_block(task)}"
            f"{_np_contract_block(task)}"
            f"TASK:\n{_np_cap(task['prompt'], 600)}\n\n"
            "Write a WORKING PLAN for the draft you are about to produce from "
            "this spec. No code and no code blocks. Cover, under clear "
            "headings:\n"
            "1. SECTIONS TO DELIVER - every section of the finished draft, "
            "in order, one per line.\n"
            "2. INTERFACES - every function, type, and entry point the draft "
            "will define, with EXACT signatures, one per line.\n"
            "3. INVARIANTS - rules the implementation must never break.\n"
            "4. SPEC GAPS AND ASSUMPTIONS - where the spec is silent, and the "
            "assumption you will build on (each marked as an assumption).\n"
            "5. BUILD ORDER - the order you will write the pieces in.")
    plan = _np_call("You are the drafting model, planning before you write. "
                    "Output the plan only.", user, NP_PLAN_MAX_TOKENS)
    if not plan:
        raise ValueError("PLAN call returned nothing")
    return plan


# ---- stage 2: SCAN (check the thinking against the spec, fresh eyes)
def _np_scan(task, plan):
    user = (f"SPEC:\n{_np_cap(task['spec'], NP_SPEC_PLAN_TOKENS)}\n\n"
            f"{_np_brief_block(task)}"
            f"{_np_contract_block(task)}"
            f"PLAN:\n{_np_cap(plan, 2900)}\n\n"
            "Compare the PLAN against the SPEC. List ONLY the places where "
            "the plan breaks, ignores, contradicts, or outruns the spec - "
            "one correction per line, each starting with '- '. If the plan "
            "is faithful to the spec, reply with the single line: "
            "NO CORRECTIONS.")
    return _np_call("You are reviewing a plan against its spec. Output the "
                    "corrections list only.", user, NP_SCAN_MAX_TOKENS)


# ---- stage 3 support: NOTE (the running state note, updated per part)
def _np_note(task, plan, note, part_text):
    user = ("PLAN (for what comes next):\n" + _np_cap(plan, 800)
            + "\n\nSTATE NOTE SO FAR:\n"
            + (_np_cap(note, 650) if note else "(empty - seed it from the plan)")
            + "\n\nDRAFT PART JUST WRITTEN:\n" + _np_excerpt(part_text, 3200)
            + "\n\nUpdate the state note for the model that will write the "
              "NEXT part. Keep it compact, with exactly these parts: "
              "SECTIONS DONE (names); INTERFACES COMMITTED (signatures "
              "copied VERBATIM from the part just written); DECISIONS "
              "(choices later parts must honor); NEXT STEP (what the next "
              "part must write). Output the updated state note only.")
    new_note = _np_call("You keep the drafter's notepad. Output the updated "
                        "state note only.", user, NP_NOTE_MAX_TOKENS)
    if not new_note:
        raise ValueError("NOTE call returned nothing")
    return new_note


# ---- stage 3: DRAFT (stitched parts, notepad riding in every prompt)
def _np_draft(task, plan, corrections):
    """Mirrors llm()'s stitch discipline - parts concatenated verbatim,
    a 'continue exactly where you stopped' instruction, NP_DRAFT_MAX_PARTS
    parts of at most NP_DRAFT_PART_TOKENS (fix14) - but rebuilds each part's prompt
    inside the window budget: spec + plan + scan corrections + state
    note, with the previous part carried as its capped tail in the
    assistant slot (the same slot the base carries continuations in).

    FIX2 (fix 1): parts assemble ONLY from the content channel. Any
    reasoning a part produces is collected and returned separately so
    the caller can file it in the paper trail - it never enters the
    draft, and it never rides in the assistant slot as a 'previous
    part'. A part whose content channel carries no draft text (a
    reasoning-only or empty generation) FAILS THE STAGE loudly: prose
    about the draft is not a draft part, and stitching deliberation
    into the answer is exactly how the first notepad run shipped
    transcripts as deliverables. Returns (text, parts, reasoning)."""
    note = ""
    note_alive = True
    cblock = _np_contract_block(task)   # fix15: rides every part + continuation
    text, prev_chunk, parts = "", "", 0
    reasoning_trail = []
    while parts < NP_DRAFT_MAX_PARTS:
        ticker(state="working", part=parts + 1, parts=NP_DRAFT_MAX_PARTS, tokens=0, force=True)
        user = (f"SPEC:\n{_np_cap(task['spec'], NP_SPEC_DRAFT_TOKENS)}\n\n"
                f"{_np_brief_block(task)}"
                f"{cblock}"
                f"YOUR PLAN:\n{_np_cap(plan, 2200)}\n\n"
                "PLAN CORRECTIONS (the plan was checked against the spec - "
                f"honor these):\n{_np_cap(corrections, 700) if corrections else '(none)'}\n\n"
                "STATE NOTE (your notepad - what is already written and "
                f"decided):\n{_np_cap(note, 650) if note else '(nothing written yet - start from the plan)'}\n\n"
                f"TASK:\n{_np_cap(task['prompt'], 500)}")
        messages = [{"role": "system", "content": _TEXT_SYSTEM},
                    {"role": "user", "content": user}]
        if prev_chunk:
            messages.append({"role": "assistant", "content": _np_cap_tail(prev_chunk, 700)})
            messages.append({"role": "user", "content":
                             "Continue exactly where you stopped. Do not repeat, recap, "
                             "or restart anything - pick up mid-sentence or mid-code-block "
                             "and carry on to the end. Follow your plan and state note."
                             + (("\n\n" + cblock.rstrip()) if cblock else "")})
        raw_content, part_reasoning, why = llm_call_split(messages, NP_DRAFT_PART_TOKENS)
        chunk = _np_visible_content(raw_content)
        if _np_degenerate(chunk):
            # fix13 '?' RE-ROLL: this part came back as a flood of '?'
            # characters - a generation collapse, not draft text.
            # Re-ask for THIS part once with the same prompt and keep
            # whichever attempt is less degenerate. A failed re-roll
            # keeps the original part; the gate judges what's left.
            log(f"{task['id']}: notepad DRAFT part {parts + 1} came back degenerate "
                f"('?' flood, ratio {_np_qmark_ratio(chunk):.2f}) - re-rolling the part once")
            try:
                raw2, _rsn2, _why2 = llm_call_split(messages, NP_DRAFT_PART_TOKENS)
                chunk2 = _np_visible_content(raw2)
                if chunk2.strip() and _np_qmark_ratio(chunk2) < _np_qmark_ratio(chunk):
                    chunk = chunk2
                    log(f"{task['id']}: notepad DRAFT part {parts + 1} re-roll accepted "
                        f"(ratio {_np_qmark_ratio(chunk):.2f})")
            except Exception as e:
                log(f"{task['id']}: notepad DRAFT part {parts + 1} re-roll failed ({e}) "
                    f"- original part kept")
        collapsed = False
        cut = _np_collapse_cut(chunk)
        if cut >= 0:
            # fix14 anti-poison: cut the part where the collapse
            # starts (the fix13 re-roll above has already had its
            # chance at a cleaner take). What survives is clean
            # draft; the flood never becomes the next part's tail,
            # the state note's input, or assembled text. A part
            # that is ALL flood leaves an empty chunk, and the
            # empty-chunk refusal below fails the stage loudly
            # instead of stitching poison.
            log(f"{task['id']}: notepad DRAFT part {parts + 1} hit a "
                f"'?' collapse at char {cut} - part truncated there "
                f"({len(chunk) - cut} chars of flood discarded)")
            chunk = chunk[:cut].rstrip()
            collapsed = True
        if part_reasoning.strip():
            reasoning_trail.append(part_reasoning.strip())
        if not chunk.strip():
            raise ValueError(
                f"DRAFT part {parts + 1} produced no content-channel draft text "
                "(reasoning-only, empty, or all-collapse generation) - "
                "refusing to assemble an answer from deliberation")
        text += chunk
        prev_chunk = chunk
        parts += 1
        if why != "length" and not collapsed:
            # A collapse-truncated part means the draft is NOT
            # finished even when the model stopped on its own:
            # the next part continues from the clean tail.
            break
        if note_alive:  # a next part exists: update the note it will read
            try:
                note = _np_note(task, plan, note, chunk)
            except Exception as e:
                log(f"{task['id']}: notepad NOTE failed ({e}) - note frozen at its "
                    "last good state, drafting continues")
                note_alive = False
    if _np_plan_interfaces(plan) and "```" not in text:
        raise ValueError("notepad draft carries no code fences although the "
                         "plan promises interfaces - prose is not a draft")
    return text, parts, "\n\n".join(reasoning_trail)


# ---- stage 4a: CHECK, mechanical layer (supervisor code, no model)
_NP_ELISION_MARKERS = ("omitted for brevity", "rest unchanged", "and so on")


# fix7: headers that belong to the task file's own scaffolding (the
# spec/prompt frame every queue task is written in), never to the
# deliverable. Matched as lowercase prefixes.
_NP_SPEC_SCAFFOLDING = ("engine facts", "context", "task",
                        "return format", "standing rules")


def _np_promised_sections(task, plan):
    """Section names the draft must contain: ONLY the plan's promised
    list (items under its SECTIONS heading). fix9: the spec body's own
    headers are the task file's frame (THE WORK / MUST NOT /
    ACCEPTANCE), not sections of the deliverable - harvesting them
    (the pre-fix9 behaviour) failed every draft on sections it was
    never asked to write, the fix7 scaffolding bug one level deeper."""
    names, in_block = [], False
    for ln in plan.splitlines():
        s = ln.strip()
        if s.startswith("#"):
            in_block = "section" in s.lower()
            continue
        if in_block:
            item = ""
            if s[:1] in "-*+" and s[1:2].isspace():
                item = s[1:]
            elif re.match(r"\d+[.)]\s", s):
                item = re.sub(r"^\d+[.)]\s*", "", s)
            if item:
                name = item.strip().strip("*`").split(":")[0].strip()
                if name:
                    names.append(name)
    out = []
    for n in names:
        # fix7: spec-scaffolding headers are the task file's own frame,
        # not sections the deliverable promises: demanding them as draft
        # sections FAILed every draft (including shipped ones) and taught
        # everyone to ignore FAIL lines. The plan's SECTIONS list is the
        # deliverable's promise. (fix9: spec headers are no longer
        # harvested at all - see the docstring.)
        low = n.lower()
        if not n or low in ("spec", "prompt"):
            continue
        if any(low.startswith(sc) for sc in _NP_SPEC_SCAFFOLDING):
            continue
        if n not in out:
            out.append(n)
    return out[:40]


# Words that are never interface names, however the plan phrases them.
# The first notepad run's checker passed an "interface" on the bare word
# "class" (fix2): extraction stops that at the source, and the structural
# gate below would refuse it anyway.
_NP_NON_INTERFACES = frozenset({
    "if", "for", "while", "return", "switch", "case", "sizeof",
    "class", "struct", "enum", "union", "namespace", "template",
    "typename", "using", "typedef", "concept", "requires",
    "int", "void", "bool", "char", "float", "double", "long", "short",
    "auto", "const", "static", "virtual", "inline", "extern", "friend",
    "public", "private", "protected", "unsigned", "signed",
    "new", "delete", "this", "true", "false", "nullptr", "override",
    "final", "noexcept", "constexpr", "and", "or", "not",
})


def _np_plan_interfaces(plan):
    """Interface names the plan commits to: identifiers called with '('
    in backticked spans, plus signature-shaped lines inside the plan's
    INTERFACES block. fix9: the line scan used to read the WHOLE plan,
    so ordinary prose ending in 'word (' ('returns the value (',
    'stored internally (') committed the draft to define functions
    named 'value' and 'internally', and the gate failed every draft
    that did not. Interfaces are committed in the plan's INTERFACES
    section (the plan prompt puts them there, one per line) and in
    backticks, which are deliberate markup wherever they appear;
    prose elsewhere in the plan commits nothing."""
    names = []
    for m in re.finditer(r"`([^`\n]{1,120})`", plan):
        mm = re.match(r"\s*(?:[A-Za-z_][\w:.<>]*\s+)*([A-Za-z_]\w*)\s*\(", m.group(1))
        if mm:
            names.append(mm.group(1))
    in_block = False
    for ln in plan.splitlines():
        s = ln.strip()
        if s.startswith("#") or re.match(r"\d+\s*[.)]\s", s):
            in_block = "interface" in s.lower()
            continue
        if not in_block:
            continue
        s = s.lstrip("-*+ ").strip("`")
        mm = re.match(r"(?:[A-Za-z_][\w:.<>]*\s+)+([A-Za-z_]\w*)\s*\(", s)
        if mm:
            names.append(mm.group(1))
    out = []
    for n in names:
        if n not in out and n.lower() not in _NP_NON_INTERFACES:
            out.append(n)
    return out[:60]


_NP_TRUNCATION_MARKERS = ("[... truncated", "[... earlier text truncated",
                          "[… earlier text truncated",
                          "truncated to fit the context window")


def _np_fenced_code(draft):
    """Only the text inside ``` fences - the deliverable's code. Prose
    around the fences can NAME an interface; it cannot define one."""
    return "\n".join(re.findall(r"```[^\n]*\n(.*?)```", draft, re.S))


def _np_definition_re(name):
    """A DEFINITION of `name`: a function signature followed by a body
    { ... } (trailing qualifiers, a trailing return type, and a
    constructor initializer list are allowed between the signature and
    the brace), or a struct/class/enum named `name` with a body. A
    declaration (`name(...);`), a call site, and a mention in prose all
    fail this - intentionally (fix2 fix 3)."""
    n = re.escape(name)
    # fix11: the signature group tolerates one level of nested parens -
    # a std::function<bool(...)> parameter hid a real definition from
    # this check exactly as it hid it from the prototype extractor
    # (1256's RegistryValidate is defined, twice, in its draft).
    fn = (r"(?<!\w)" + n + r"\s*\((?:[^;{}()]|\([^;{}()]*\))*\)\s*"
          r"(?:const\s*)?(?:noexcept(?:\s*\([^)]*\))?\s*)?"
          r"(?:override\s*)?(?:final\s*)?"
          r"(?:->\s*[^{;]+?)?(?::\s*[^{;]+?)?\{")
    ty = (r"\b(?:struct|class|enum(?:\s+class)?)\s+" + n
          + r"\b\s*(?::[^{;]*)?\{")
    return re.compile(fn + "|" + ty)


def _np_section_present(draft, name):
    """A required section counts only as a markdown HEADER - or a line
    that is the section title standing alone, optionally bolded -
    OUTSIDE code fences. The old check also accepted the name appearing
    anywhere in the text, which let spec echoes and deliberation pass
    as delivered sections. Numbering and parenthetical decoration on
    either side are tolerated."""
    target = re.sub(r"\s*\(.*?\)\s*$", "", name.strip().lower()).strip()
    if not target:
        return False
    in_fence = False
    for ln in draft.splitlines():
        s = ln.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        bold = re.match(r"^(?:\*\*|__)(.+?)(?:\*\*|__)$", s)
        if s.startswith("#"):
            title_raw = s.lstrip("#").strip().strip("*`").strip()
        elif bold:  # a line that is only a bolded title counts as a header
            title_raw = bold.group(1).strip()
        else:
            continue  # ordinary prose never counts as a section
        title = re.sub(r"\s*\(.*?\)\s*$", "", title_raw.lower()).strip()
        title = re.sub(r"^\d+\s*[.)]\s*", "", title)
        if (title == target or title.startswith(target + " ")
                or title.startswith(target + ":")
                or target in title or title in target):
            return True
    return False


def _np_clean_ending(draft):
    """(ok, detail): the deliverable must END like a finished document -
    no embedded context-window truncation markers (the first run's 810
    stitch baked in 14 of them), balanced code fences, and a final line
    that closes rather than trailing off mid-sentence."""
    for m in _NP_TRUNCATION_MARKERS:
        if m in draft:
            return False, f"embedded truncation marker in the draft: {m!r}"
    fence_lines = [ln for ln in draft.splitlines() if ln.strip().startswith("```")]
    if len(fence_lines) % 2:
        return False, "unbalanced code fences (a fence never closes)"
    tail = draft.rstrip()
    if not tail:
        return False, "draft is empty"
    last = tail.splitlines()[-1].strip()
    if last.startswith("```") or last.startswith("#"):
        return True, ""
    if tail.endswith(("(", ",", "+", "-", "*", "/", "=", "<", ">", "&", "|", "\\")):
        return False, "draft trails off mid-expression or mid-sentence"
    if tail[-1] in (".", "!", "?", ":", ";", ")", "]", "}", '"', "'", "`", "*") \
            or tail.endswith("*/"):
        return True, ""
    return False, "final line does not close the document (possible truncation)"


def _np_mechanical(task, plan, draft):
    """STRUCTURAL pass/fail list: (check, ok, detail) triples. This is
    also the completion gate (fix2 fixes 3 + 5): every entry must pass
    before a notepad card may be stamped complete. The first run's
    version tested string presence - an interface 'present' as a word
    in reasoning prose passed, and sections passed on spec echoes. Here
    an interface counts ONLY as a definition with a body inside a code
    fence, and a section ONLY as a header."""
    results = []
    code = _np_fenced_code(draft)
    # fix9: the '[PROVISIONAL]' marker check is GONE. No stage prompt
    # asks the drafter to write that marker and nothing in this file
    # stamps it - the gate demanded a string with no producer, and it
    # failed every draft of the 2026-10-19 trial burn on its own.
    promised = _np_promised_sections(task, plan)
    if not promised:
        results.append(("sections: none promised by the plan", True,
                        "the plan's SECTIONS list was empty or unreadable - "
                        "no section checks applied (fix9: an unpromised "
                        "section cannot fail a draft)"))
    for sec in promised:
        ok = _np_section_present(draft, sec)
        results.append((f"section present: {sec}", ok,
                        "" if ok else "not found as a header in the draft"))
    # fix11: a plan-promised name the draft DECLARES and marks as a
    # TODO-assumed seam is a consumed sibling, not a missing
    # deliverable - house cards FORBID this card to own it, so
    # demanding its body failed every seam-using draft of the burns
    # (1223). The credit is narrow (a declaration AND a TODO mark,
    # both in the draft itself) and reports as a named pass so the
    # grader sees every credited seam.
    _seam_shapes, _seam_starts, _seam_params = \
        _np_sig_draft_prototypes(_np_sig_strip(code))
    _seam_todo = _np_todo_assumed(draft)
    for name in _np_plan_interfaces(plan):
        ok = _np_definition_re(name).search(code) is not None
        if not ok and name in _seam_shapes and name in _seam_todo:
            results.append((f"interface defined: {name}", True,
                            "declared as a TODO-assumed seam (no body) - "
                            "a consumed sibling this card must not own; "
                            "grader verifies the assumed signature"))
            continue
        results.append((f"interface defined: {name}", ok,
                        "" if ok else "no definition with a body inside a code fence"))
    for marker in _NP_ELISION_MARKERS:
        hits = [i + 1 for i, ln in enumerate(draft.splitlines()) if marker in ln.lower()]
        results.append((f"no elision marker '{marker}'", not hits,
                        "" if not hits else f"found on line(s) {hits[:5]}"))
    ok, why = _np_clean_ending(draft)
    results.append(("clean ending (no truncation, fences balanced)", ok, why))
    # fix8: signature/consistency layer (stage 4a2, defined below) -
    # contract shapes from the spec vs the draft's declarations and
    # definitions, plus the silent-invention call scan.
    results += _np_signature_layer(task, draft)
    return results


# ---- stage 4a2: SIGNATURE / CONSISTENCY LAYER (fix8, reliability trial T2)
# The structural gate above proves a planned interface is DEFINED with a
# body. It never compares the SHAPE of what was written against the
# contract the spec stated, it ignores bare declarations entirely, and it
# never looks at call sites. Joe's hand-grading caught the cost three
# times in one batch: 1220 defined EngineResize(int, int) stubs against
# the family's real (uint32_t, uint32_t, DXGI_FORMAT) contract and the
# gate passed it; 1219 CALLED EngineGetCurrentFenceValue with only a
# comment standing in for a declaration; drafts routinely call helpers
# that exist nowhere - not in the spec, not in the file, not in any
# TODO. This layer checks exactly those three things, mechanically:
# (1) every declaration/definition of a spec-contracted name must match
#     the contract's arity, parameter types and return type;
# (2) a name declared twice in one draft with two different shapes is a
#     contradiction, contract or no contract;
# (3) a call to a name that is not defined, not declared, not in the
#     spec, not TODO-assumed and not a known external is a SILENT
#     INVENTION and fails. TODO-assumed-but-undeclared names do NOT
#     fail (house rules allow marked assumptions) - they are listed in
#     one WARN triple for the human grader.
# Contracts are only as present as the spec states them: a spec that
# never restates a sibling signature leaves that sibling invisible
# here (1220's own spec does exactly that; its stubs are caught only
# when the draft is checked against 1219's spec). Queue cards must
# restate the signatures they touch. The layer never raises: a crash
# inside a gate must fail the draft closed, not kill the queue.

_NP_SIG_KNOWN_EXTERNALS = frozenset({
    # Win32 / DXGI / D3D12 entry points a draft may legitimately call.
    "CreateDXGIFactory1", "CreateDXGIFactory2", "D3D12CreateDevice",
    "D3D12GetDebugInterface", "D3D12SerializeRootSignature",
    "OutputDebugStringA", "OutputDebugStringW", "GetModuleHandleA",
    "GetModuleHandleW", "GetProcAddress", "QueryPerformanceCounter",
    "QueryPerformanceFrequency", "Sleep", "GetLastError", "SetLastError",
    # C runtime.
    "memcpy", "memset", "memmove", "strlen", "strcmp", "strncmp",
    "strncpy", "snprintf", "sprintf", "vsnprintf", "printf", "fprintf",
    "malloc", "free", "calloc", "realloc",
    # <cstring> family (fix13): memcmp was flagged as a silent
    # invention in 3 of the 10 reports in the Oct 20 tally while
    # its siblings above were already credited - the whole family
    # belongs to the same unconditional C-runtime credit.
    "memcmp", "memchr", "strcpy", "strcat", "strncat", "strchr",
    "strrchr", "strstr", "strtok", "strspn", "strcspn", "strpbrk",
    "strerror", "memccpy",
})

# C math functions (fix9): NOT unconditional externals - they count as
# declared only when the draft's fenced code actually includes the
# header that declares them (<cmath> or <math.h>). A draft that calls
# sqrtf with no include anywhere genuinely does not compile, and the
# trial burn's drafts did exactly that; a draft that includes the
# header has done nothing wrong and must not fail for it.
_NP_SIG_CMATH = frozenset({
    "sqrt", "sqrtf", "fabs", "fabsf", "abs", "fabsd",
    "sin", "sinf", "cos", "cosf", "tan", "tanf",
    "asin", "asinf", "acos", "acosf", "atan", "atanf",
    "atan2", "atan2f", "sinh", "cosh", "tanh",
    "exp", "expf", "log", "logf", "log2", "log2f", "log10",
    "pow", "powf", "floor", "floorf", "ceil", "ceilf",
    "round", "roundf", "trunc", "truncf", "fmod", "fmodf",
    "fmin", "fminf", "fmax", "fmaxf", "hypot", "hypotf",
    "fma", "fmaf", "remainder", "copysign", "copysignf",
})

# Win32 core (fix11): same include-gated treatment as C math - these
# names count as declared ONLY when the draft's fenced code includes
# <windows.h>. The fix9/fix10 burns failed host-layer drafts for
# calling CreateEvent / WaitForSingleObject / CloseHandle with the
# header included at the top of the file: ordinary platform calls
# are not silent inventions, but a draft calling them WITHOUT the
# include still does not compile and still fails.
_NP_SIG_WIN32 = frozenset({
    "CreateEvent", "CreateEventEx", "CreateMutex", "CreateMutexEx",
    "CreateSemaphore", "CreateSemaphoreEx", "ReleaseMutex",
    "ReleaseSemaphore", "SetEvent", "ResetEvent",
    "WaitForSingleObject", "WaitForSingleObjectEx",
    "WaitForMultipleObjects", "WaitForMultipleObjectsEx",
    "SignalObjectAndWait", "CloseHandle", "DuplicateHandle",
    "GetHandleInformation", "CreateFile", "CreateFileA", "CreateFileW",
    "ReadFile", "WriteFile", "ReadFileEx", "WriteFileEx",
    "GetFileSize", "GetFileSizeEx", "SetFilePointer",
    "SetFilePointerEx", "SetEndOfFile", "FlushFileBuffers",
    "LockFile", "UnlockFile", "DeleteFile", "DeleteFileA",
    "DeleteFileW", "MoveFile", "MoveFileA", "MoveFileW", "MoveFileEx",
    "MoveFileExA", "MoveFileExW", "CopyFile", "CopyFileA", "CopyFileW",
    "GetFileAttributes", "GetFileAttributesA", "GetFileAttributesW",
    "SetFileAttributes", "CreateDirectory", "CreateDirectoryA",
    "CreateDirectoryW", "RemoveDirectory", "RemoveDirectoryA",
    "RemoveDirectoryW", "FindFirstFile", "FindFirstFileA",
    "FindFirstFileW", "FindNextFile", "FindNextFileA",
    "FindNextFileW", "FindClose", "GetCurrentDirectory",
    "SetCurrentDirectory", "GetFullPathName", "GetFullPathNameA",
    "GetFullPathNameW", "GetTempPath", "GetTempPathA", "GetTempPathW",
    "GetTempFileName", "VirtualAlloc", "VirtualAllocEx", "VirtualFree",
    "VirtualFreeEx", "VirtualProtect", "VirtualProtectEx",
    "VirtualQuery", "HeapAlloc", "HeapReAlloc", "HeapFree",
    "HeapCreate", "HeapDestroy", "GetProcessHeap", "GlobalAlloc",
    "GlobalFree", "GlobalLock", "GlobalUnlock", "LocalAlloc",
    "LocalFree", "InitializeCriticalSection",
    "InitializeCriticalSectionEx",
    "InitializeCriticalSectionAndSpinCount", "EnterCriticalSection",
    "TryEnterCriticalSection", "LeaveCriticalSection",
    "DeleteCriticalSection", "InitializeSRWLock",
    "AcquireSRWLockExclusive", "ReleaseSRWLockExclusive",
    "AcquireSRWLockShared", "ReleaseSRWLockShared",
    "WakeConditionVariable", "WakeAllConditionVariable",
    "SleepConditionVariableCS", "SleepConditionVariableSRW",
    "InitOnceExecuteOnce", "CreateThread", "CreateRemoteThread",
    "ExitThread", "TerminateThread", "SuspendThread", "ResumeThread",
    "GetCurrentThread", "GetCurrentThreadId", "GetCurrentProcess",
    "GetCurrentProcessId", "GetExitCodeThread", "GetExitCodeProcess",
    "CreateProcess", "CreateProcessA", "CreateProcessW", "SleepEx",
    "SwitchToThread", "GetTickCount", "GetTickCount64", "GetSystemTime",
    "GetLocalTime", "GetSystemTimeAsFileTime", "InterlockedIncrement",
    "InterlockedDecrement", "InterlockedExchange",
    "InterlockedExchangeAdd", "InterlockedCompareExchange",
    "InterlockedIncrement64", "InterlockedDecrement64",
    "InterlockedExchange64", "InterlockedCompareExchange64",
    "InterlockedAnd", "InterlockedOr", "InterlockedXor",
    "CreateIoCompletionPort", "GetQueuedCompletionStatus",
    "PostQueuedCompletionStatus", "CancelIo", "CancelIoEx",
    "GetOverlappedResult", "FormatMessage", "FormatMessageA",
    "FormatMessageW", "RaiseException", "IsDebuggerPresent",
    "DebugBreak", "GetModuleFileName", "GetModuleFileNameA",
    "GetModuleFileNameW", "LoadLibrary", "LoadLibraryA", "LoadLibraryW",
    "LoadLibraryEx", "FreeLibrary", "GetEnvironmentVariable",
    "GetEnvironmentVariableA", "GetEnvironmentVariableW",
    "SetEnvironmentVariable", "ExpandEnvironmentStrings",
    "GetCommandLine", "GetCommandLineA", "GetCommandLineW",
    "MultiByteToWideChar", "WideCharToMultiByte",
})

# Header -> the names an include of it credits (fix11 generalises the
# fix9 <cmath> rule; lookup is by the include's basename, lowercased).
_NP_SIG_HEADER_CREDITS = {
    "cmath": _NP_SIG_CMATH,
    "math.h": _NP_SIG_CMATH,
    "windows.h": _NP_SIG_WIN32,
}

_NP_SIG_SKIP_CALLS = frozenset({
    "if", "for", "while", "switch", "return", "sizeof", "catch",
    "static_assert", "decltype", "alignof", "noexcept",
    "static_cast", "dynamic_cast", "const_cast", "reinterpret_cast",
})

# Words that prove a token sequence is a TYPE, for plausibility tests.
_NP_SIG_TYPE_WORDS = frozenset({
    "void", "bool", "char", "wchar_t", "int", "long", "short", "float",
    "double", "signed", "unsigned", "size_t", "int8_t", "int16_t",
    "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "HRESULT", "HWND", "HINSTANCE", "HMODULE", "HANDLE", "BOOL",
    "DWORD", "UINT", "INT", "BYTE", "WORD", "FLOAT", "SIZE_T",
    "DXGI_FORMAT", "D3D_FEATURE_LEVEL",
})

# Language constructs that look like calls in the call scan but are
# not functions (fix12, from the 1316 autopsy): the allocation
# operators themselves ('new (nothrow) T(...)' scans as a call to
# 'new'), and functional casts to a primitive/known type name
# ('float(x)', 'uint32_t(n)', 'HWND(0)') - the cast target is a
# TYPE_WORD, never a declared function. A constructor call after
# 'new' ('new Foo(...)') is handled in the scan itself: the name
# directly following the 'new' keyword is a type being constructed,
# not a function being called. Teeth are unchanged: an ordinary
# invented name in call position still fails.
_NP_SIG_NOT_CALLS = frozenset({"new", "delete"}) | _NP_SIG_TYPE_WORDS

# Spec-prose words that are never a contracted function name.
_NP_SIG_SPEC_STOPNAMES = frozenset({
    "returns", "requires", "takes", "uses", "calls", "means", "note",
    "see", "if", "for", "while", "return", "sizeof", "and", "or", "the",
})

_NP_SIG_PROTO_RE = re.compile(
    r"([A-Za-z_][\w\s:<>,*&]*?)\s*(?<!\w)([A-Za-z_]\w*)\s*"
    r"\(((?:[^;{}()]|\([^;{}()]*\))*)\)")
_NP_SIG_ARROW_RE = re.compile(
    r"([A-Za-z_]\w*)\s*\(((?:[^;{}()]|\([^;{}()]*\))*)\)\s*(?:->|→)\s*"
    r"([A-Za-z_][\w:<>]*(?:[*&]+)?)")


def _np_sig_strip(text, strings=False):
    """Remove /* */ and // comments (and optionally string/char literal
    contents). Signatures and call sites never live in comments; a
    commented-out prototype must not register as a declaration, and a
    call 'documented' in a comment is exactly the 1219 defect shape."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    if strings:
        text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
        text = re.sub(r"'(?:\\.|[^'\\])'", "''", text)
    return text


def _np_sig_norm_type(raw):
    """Canonical form of ONE type as written: storage classes dropped,
    scope prefixes dropped (std::size_t -> size_t), const moved to the
    front, and the Windows integer spellings aliased to the fixed-width
    names (unsigned int/UINT -> uint32_t, unsigned long long/UINT64 ->
    uint64_t, int/long -> int32_t; unsigned long is 32-bit on this
    Windows target - LLP64 - so it aliases to uint32_t too). Parameter
    NAMES never reach this function, so what is compared is pure shape."""
    s = raw.strip()
    s = re.sub(r"\b(?:static|extern|inline|virtual|friend|mutable)\b",
               " ", s)
    s = re.sub(r"\b[A-Za-z_]\w*::", "", s)
    s = re.sub(r"\s*([*&<>,])\s*", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    is_const = bool(re.search(r"\bconst\b", s))
    s = re.sub(r"\bconst\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    toks = s.split(" ") if s else []
    suffix = ""
    if toks and re.search(r"[*&]+$", toks[-1]):
        m = re.search(r"([*&]+)$", toks[-1])
        suffix = m.group(1)
        toks[-1] = toks[-1][:-len(suffix)]
        if not toks[-1]:
            toks.pop()
    whole = {
        ("unsigned", "long", "long"): "uint64_t",
        ("unsigned", "long"): "uint32_t",
        ("unsigned", "int"): "uint32_t",
        ("unsigned",): "uint32_t",
        ("long", "long"): "int64_t",
        ("long",): "int32_t",
        ("int",): "int32_t",
    }.get(tuple(toks))
    single = {"UINT64": "uint64_t", "UINT": "uint32_t",
              "DWORD": "uint32_t", "INT": "int32_t", "BOOL": "bool",
              "SIZE_T": "size_t", "BYTE": "uint8_t",
              "WORD": "uint16_t"}.get(toks[0]) if len(toks) == 1 else None
    core = whole or single or " ".join(toks)
    return ("const " if is_const else "") + core + suffix


def _np_sig_split_params(params):
    """Split a parameter list on TOP-LEVEL commas only (depth-aware over
    (), <>, [] and {}), so a template or default value never splits."""
    out, depth, cur = [], 0, ""
    for ch in params:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return out


def _np_sig_norm_params(params):
    """Canonical parameter-TYPE list for one prototype, or None when the
    prototype's parameters are UNSPECIFIED - bare names with no types
    (a spec writing 'ViewportSrvFree(cpu, gpu)' has promised nothing
    about shape, so nothing may be compared). An empty list means the
    prototype genuinely takes no parameters ('()' or '(void)')."""
    p = params.strip()
    if "..." in p:
        # fix9: elided shorthand ('Vec2 origin...', 'float centre...')
        # is the spec declining to state the full parameter list. The
        # pre-fix9 code turned 'origin...' into a literal parameter
        # TYPE that no expanded draft signature could ever equal, so
        # every contract written in shorthand failed its own draft.
        # Elided = unspecified, the same verdict bare names get below.
        return None
    if p in ("", "void"):
        return []
    norm = []
    for raw in _np_sig_split_params(p):
        one = raw.strip()
        if not one:
            continue
        if one == "...":
            norm.append("...")
            continue
        if re.fullmatch(r"[A-Za-z_]\w*", one) \
                and one not in _NP_SIG_TYPE_WORDS:
            return None            # a bare name: shape unspecified
        if "(*" in one:            # function-pointer param: compare the
            norm.append(re.sub(r"\s+", "", one))   # literal text; two
            continue               # sides written alike still match
        one = re.split(r"(?<![<>=!])=(?![=])", one)[0].strip()
        is_array = "[" in one
        if is_array:
            one = one[:one.index("[")].strip()
        toks = one.split()
        # Drop the trailing parameter NAME: the last token, when what
        # precedes it still carries a type signal (a type word, a
        # capitalised/qualified name, or a pointer/reference suffix).
        if len(toks) >= 2 and re.fullmatch(r"[A-Za-z_]\w*", toks[-1]):
            head = " ".join(toks[:-1])
            if any(w in _NP_SIG_TYPE_WORDS for w in toks[:-1]) \
                    or re.search(r"[*&:<>]|[A-Z]", head):
                toks = toks[:-1]
        # fix11: a multi-token 'parameter' with no type signal in ANY
        # token is a prose fragment the spec extractor swallowed
        # ('the last presented frame's fence value'), not a stated
        # type - the prototype's shape is UNSPECIFIED, the same
        # verdict a bare name gets, never a garbage multi-word type.
        if len(toks) >= 2 and not any(
                t in _NP_SIG_TYPE_WORDS or t in _NP_SIG_RET_MODIFIERS
                or re.search(r"[A-Z*&:<>]", t)
                or t.rstrip("*&").endswith("_t") for t in toks):
            return None
        t = _np_sig_norm_type(" ".join(toks))
        if is_array and not t.endswith(("*", "&")):
            t += "*"
        norm.append(t)
    return norm


_NP_SIG_RET_MODIFIERS = frozenset({
    "const", "unsigned", "signed", "long", "short", "static", "extern",
    "inline", "virtual", "friend", "struct", "class", "enum", "mutable",
})


def _np_sig_ret_trim(ret):
    """The return type is the SUFFIX of the captured span. Specs embed
    prototypes inside prose ('passed in as a parameter: bool
    HostCreateDeviceAndQueue(HWND mainWindow)', 'provide void
    EngineCollectRetired(...)'), and the lazy prototype regex swallows
    the prose into the return span. Walk from the end: the last token
    is the type name; everything before it must be a modifier, a scope
    or a template token - the first token that is none of those ends
    the type. What remains is the prototype the spec actually stated."""
    toks = ret.replace(",", " ").split()
    if not toks:
        return ""
    # fix11: a trailing scope token ('int AssetRegistry::' from an
    # out-of-line Class:: definition) is the class scope the name
    # capture consumed, never part of the return type - dropping it
    # restores the real return type the pre-fix11 trim lost ('int'
    # normalised to '' and every such method 'mismatched').
    while toks and toks[-1].endswith("::"):
        toks.pop()
    if not toks:
        return ""
    keep = [toks[-1]]
    for tok in reversed(toks[:-1]):
        if tok.rstrip("*&") in _NP_SIG_RET_MODIFIERS \
                or "::" in tok or "<" in tok:
            keep.append(tok)
        else:
            break
    return " ".join(reversed(keep))


def _np_sig_ret_plausible(ret):
    """True when the TRIMMED return span is a believable type: every
    token type-like, and the final token (the type name itself) a real
    type signal - a type word, a capitalised name, a :: scope, a
    template bracket, or a _t name."""
    trimmed = _np_sig_ret_trim(ret)
    if not trimmed:
        return False
    toks = trimmed.split()
    for tok in toks:
        base = tok.rstrip("*&<>")
        if base in _NP_SIG_TYPE_WORDS or base in _NP_SIG_RET_MODIFIERS:
            continue
        if re.fullmatch(r"[A-Z][\w:]*", base) or "::" in tok \
                or "<" in tok or base.endswith("_t"):
            continue
        return False
    last = toks[-1].rstrip("*&<>")
    return last in _NP_SIG_TYPE_WORDS \
        or bool(re.fullmatch(r"[A-Z][\w:]*", last)) \
        or "::" in toks[-1] or "<" in toks[-1] or last.endswith("_t")


def _np_sig_statement_start(code, start):
    """True when a match begins a fresh statement (only whitespace, a
    statement boundary, or an extern prefix before it on its segment) -
    declarations and definitions do; calls buried in expressions do
    not, and must not register as declarations."""
    seg_start = max(code.rfind("\n", 0, start), code.rfind(";", 0, start),
                    code.rfind("{", 0, start), code.rfind("}", 0, start))
    seg = code[seg_start + 1:start].strip()
    return seg in ("", "extern", 'extern "C"', "public:", "private:",
                   "protected:")


def _np_sig_tok_type_like(tok):
    """One token of a return span reads as part of a TYPE: a type word,
    a modifier, a capitalised/qualified name, a template/scope mark,
    a _t name, or pure pointer/reference punctuation."""
    base = tok.rstrip("*&<>")
    if not base:
        return True                      # '*', '&' fragments
    if base in _NP_SIG_TYPE_WORDS or base in _NP_SIG_RET_MODIFIERS:
        return True
    return bool(re.fullmatch(r"[A-Z][\w:]*", base)) or "::" in tok \
        or "<" in tok or base.endswith("_t")


def _np_sig_draft_prototypes(code):
    """Every declaration/definition in the draft's code, strictly: a
    plausible return type, a statement-start position, and a ';' or '{'
    after the closing paren (past any qualifiers/initialiser list).
    Returns (shapes, name_starts, param_names): shapes maps name ->
    set of (return, params-or-None); name_starts holds the offsets of
    the names, so the call scan can skip the prototypes themselves;
    param_names holds every named parameter of every registered
    prototype (a parameter invoked in a body - a std::function
    parameter above all - is a legal call target, not an invention).

    fix11: the scan first blanks preprocessor lines and string/char
    literal contents, LENGTH-PRESERVING so offsets still align with
    the input. A prototype match that starts inside '#include'
    previously swallowed the declaration after the include whole
    (1222's extern EngineRender), and a string literal inside a
    'throw std::runtime_error("...")' line supplied fake 'shapes'.
    Draft-side matches additionally require EVERY token of the raw
    return span to be type-like: at a statement start there is no
    prose to trim, so a span starting 'throw ...' is an expression,
    never a declaration."""
    code = re.sub(r"(?m)^[ \t]*#[^\n]*",
                  lambda m: " " * len(m.group(0)), code)
    code = re.sub(r'"(?:\\.|[^"\\])*"',
                  lambda m: '"' + " " * (len(m.group(0)) - 2) + '"',
                  code)
    code = re.sub(r"'(?:\\.|[^'\\])'",
                  lambda m: "'" + " " * (len(m.group(0)) - 2) + "'",
                  code)
    shapes, starts, param_names = {}, set(), set()
    for m in _NP_SIG_PROTO_RE.finditer(code):
        ret, name, params = m.group(1), m.group(2), m.group(3)
        if name in _NP_SIG_SKIP_CALLS or not _np_sig_ret_plausible(ret):
            continue
        if not all(_np_sig_tok_type_like(t) for t in ret.split()):
            continue
        if not _np_sig_statement_start(code, m.start()):
            continue
        tail = code[m.end():m.end() + 160]
        semi, brace = tail.find(";"), tail.find("{")
        if semi == -1 and brace == -1:
            continue
        if brace != -1 and (semi == -1 or brace < semi):
            kind = "def"
        elif semi != -1:
            kind = "decl"
        else:
            continue
        shape = _np_sig_shape(ret, params)
        shapes.setdefault(name, set()).add((shape, kind))
        starts.add(m.start(2))
        for seg in _np_sig_split_params(params):
            seg = re.split(r"(?<![<>=!])=(?![=])", seg)[0].strip()
            pm = re.search(r"\(\s*\*\s*([A-Za-z_]\w*)", seg)
            if pm:
                param_names.add(pm.group(1))
                continue
            toks = seg.split()
            if len(toks) >= 2:
                cand = re.sub(r"\[.*\]$", "", toks[-1]).lstrip("*&")
                if re.fullmatch(r"[A-Za-z_]\w*", cand) \
                        and cand not in _NP_SIG_TYPE_WORDS:
                    param_names.add(cand)
    return shapes, starts, param_names


def _np_sig_spec_contracts(spec):
    """Prototypes the SPEC commits to, in document order - the LAST
    statement of a name wins (house specs self-correct: 1221's
    HostCreateDeviceAndQueue gains its HWND parameter later in the
    same bullet, and the later line is the contract). Two spellings:
    'Ret Name(params)' and the arrow form 'Name(params) -> Ret'."""
    found = []
    for m in _NP_SIG_PROTO_RE.finditer(spec):
        ret, name, params = m.group(1), m.group(2), m.group(3)
        if name in _NP_SIG_SKIP_CALLS or name in _NP_SIG_SPEC_STOPNAMES:
            continue
        if not _np_sig_ret_plausible(ret):
            continue
        # fix11: a trimmed return span containing a bare ':' is a
        # prose label ('Otherwise:'), not a type - real return types
        # carry '::' scopes or no colon at all.
        if re.search(r"(?<!:):(?!:)", _np_sig_ret_trim(ret)):
            continue
        found.append((m.start(), name, _np_sig_shape(ret, params)))
    for m in _NP_SIG_ARROW_RE.finditer(spec):
        name, params, ret = m.group(1), m.group(2), m.group(3)
        if name in _NP_SIG_SKIP_CALLS or name in _NP_SIG_SPEC_STOPNAMES:
            continue
        found.append((m.start(), name, _np_sig_shape(ret, params)))
    contracts = {}
    for _pos, name, shape in sorted(found):
        contracts[name] = shape
    return contracts



def _np_sig_shape(ret_raw, params_raw):
    """One canonical contract shape: (normalized return type, parameter
    types as a TUPLE or None when unspecified). The tuple is load-
    bearing: shapes live in sets, and a list would be unhashable."""
    params = _np_sig_norm_params(params_raw)
    return (_np_sig_norm_type(_np_sig_ret_trim(ret_raw)),
            tuple(params) if params is not None else None)


def _np_sig_shape_str(shape):
    ret, params = shape
    if params is None:
        return f"{ret} (params unspecified)"
    return f"{ret}({', '.join(params)})"


def _np_todo_assumed(draft):
    """Names a draft marks as TODO-assumed seams, read off the RAW
    draft (the TODOs live in comments by design). fix11: the scan
    follows comment BLOCKS - a TODO line plus the comment lines
    directly under it - because drafts state the assumption once and
    list the assumed signatures beneath it (1223's seam list); the
    pre-fix11 scan read only lines carrying the word TODO itself and
    so credited none of them. A non-comment line ends the block."""
    names, in_block = set(), False
    for ln in draft.splitlines():
        s = ln.strip()
        is_comment = s.startswith(("//", "/*", "*"))
        if "TODO" in ln:
            in_block = True
            names.update(re.findall(r"([A-Za-z_]\w*)\s*\(", ln))
        elif in_block and is_comment:
            names.update(re.findall(r"([A-Za-z_]\w*)\s*\(", ln))
        elif s and not is_comment:
            in_block = False
    return names


def _np_signature_layer(task, draft):
    """Stage 4a2 entry point - (check, ok, detail) triples in the
    mechanical gate's shape. NEVER raises: any internal error fails the
    draft closed with the reason, for Joe to grade by hand."""
    try:
        return _np_signature_layer_inner(task, draft)
    except Exception as exc:
        return [("sig: signature layer ran", False,
                 f"internal error in the signature layer: "
                 f"{type(exc).__name__}: {exc} - the draft is NOT "
                 "certified by this layer; grade it by hand")]


def _np_signature_layer_inner(task, draft):
    results = []
    code_raw = _np_fenced_code(draft)
    if not code_raw.strip():
        return [("sig: signature layer", True,
                 "no fenced code in the draft - nothing for the "
                 "signature layer to check (other gates judge the "
                 "draft's emptiness)")]
    code = _np_sig_strip(code_raw)
    spec = (task or {}).get("spec", "") or ""
    contracts = _np_sig_spec_contracts(spec)
    shapes, proto_starts, param_names = _np_sig_draft_prototypes(code)
    type_names = set(re.findall(
        r"\b(?:struct|class|enum(?:\s+class)?)\s+([A-Za-z_]\w*)",
        code_raw + "\n" + spec))
    # TODO-assumed names (fix11: block-aware scan, see _np_todo_assumed).
    todo_assumed = _np_todo_assumed(draft)
    declared = set(shapes)

    # (1) Contract shapes: every decl/def of a contracted name must
    # match the spec's shape for it.
    if not contracts:
        results.append(("sig: spec contracts extracted", True,
                        "no prototypes could be extracted from the spec "
                        "- contract comparison skipped; the spec may "
                        "need to restate the signatures it relies on"))
    for name in sorted(contracts):
        if name not in shapes:
            continue                 # presence is the interface check's
        cshape = contracts[name]     # job; shape is this layer's
        if cshape[1] is None:
            results.append((f"sig matches spec: {name}", True,
                            "the spec names this function's parameters "
                            "without types - shape comparison skipped"))
            continue
        bad = sorted({s for (s, _k) in shapes[name] if s != cshape})
        if bad:
            results.append((f"sig matches spec: {name}", False,
                            f"spec: {_np_sig_shape_str(cshape)} vs "
                            f"draft: {_np_sig_shape_str(bad[0])}"))
        else:
            results.append((f"sig matches spec: {name}", True, ""))

    # (2) Internal consistency: one name, two shapes, one draft.
    for name in sorted(shapes):
        distinct = {s for (s, _k) in shapes[name]}
        if len(distinct) > 1:
            listing = "; ".join(sorted(_np_sig_shape_str(s)
                                       for s in distinct))
            results.append((f"sig consistent in draft: {name}", False,
                            f"declared with {len(distinct)} different "
                            f"shapes in one draft: {listing}"))

    # (3) Silent inventions: calls accounted for by nothing.
    call_code = _np_sig_strip(code_raw, strings=True)
    accounted = declared | set(contracts) | todo_assumed \
        | _NP_SIG_KNOWN_EXTERNALS | type_names | param_names
    # fix9, generalised in fix11: an included header declares its
    # functions for the whole translation unit - calls to them are
    # accounted for ONLY when the include is really in the draft's
    # code (the credit table is _NP_SIG_HEADER_CREDITS: <cmath> and
    # <math.h> as fix9 had them, <windows.h> added by the autopsy).
    for hdr in re.findall(r"#\s*include\s*[<\"]([^>\"]+)[>\"]",
                          code_raw):
        accounted |= _NP_SIG_HEADER_CREDITS.get(
            hdr.split("/")[-1].lower(), frozenset())
    invented, seen_calls = [], set()
    for m in re.finditer(r"([A-Za-z_]\w*)\s*\(", call_code):
        name = m.group(1)
        if m.start(1) in proto_starts or name in seen_calls:
            continue
        before = call_code[m.start(1) - 1] if m.start(1) else " "
        before2 = call_code[max(0, m.start(1) - 2):m.start(1)]
        if before in ".>:" or before == "~" or before2 == "::":
            continue                 # member / qualified / destructor
        if name in _NP_SIG_SKIP_CALLS or name in _NP_SIG_NOT_CALLS \
                or name in accounted:
            continue                 # keyword / cast / accounted name
        if re.search(r"\bnew\s*$", call_code[:m.start(1)]):
            continue                 # fix12: 'new Type(...)' constructs
                                     # a type; it calls no function
        if len(name) > 1 and name.isupper():
            continue                 # ALL-CAPS: a macro, not a function
        seen_calls.add(name)
        invented.append(name)
    for name in invented[:8]:
        results.append((f"no undeclared call: {name}", False,
                        "called in the draft but never declared, "
                        "defined, contracted by the spec, TODO-assumed "
                        "or a known external - a silent invention (if "
                        "it is an assumption, mark it TODO with its "
                        "assumed signature)"))
    if len(invented) > 8:
        results.append(("no undeclared calls (remaining)", False,
                        f"plus {len(invented) - 8} more undeclared "
                        f"call name(s): {', '.join(invented[8:16])}"))

    # (4) TODO-assumed but undeclared: legal, but the grader must see
    # them in one place - each still needs a declaration to compile.
    undeclared_todo = sorted(n for n in todo_assumed
                             if n not in declared
                             and n not in _NP_SIG_SKIP_CALLS)
    if undeclared_todo:
        results.append(("TODO assumptions undeclared (warning)", True,
                        "WARN: assumed but undeclared: "
                        + ", ".join(undeclared_todo)
                        + " - house rules allow TODO-marked "
                        "assumptions, but each still needs a real "
                        "declaration before this compiles; grader: "
                        "verify the assumed signatures"))
    return results


# ---- stage 4b: CHECK, model layer (one call per draft chunk)
def _np_chunks(text, token_cap=NP_CHUNK_TOKENS):
    """Split on line boundaries into chunks of about token_cap tokens."""
    chunks, cur = [], ""
    for ln in text.splitlines(keepends=True):
        if cur and _np_tokens(cur) + _np_tokens(ln) > token_cap:
            chunks.append(cur)
            cur = ""
        cur += ln
    if cur.strip():
        chunks.append(cur)
    return chunks


_NP_CHECK_HEAD_RE = re.compile(r"^CHECK\s+CHUNK\s+(\d+)\s*:\s*(PASS|FAIL)\s*$", re.I)


def _np_parse_chunk_check(out, idx):
    """Parse one chunk's model-check output in the strict format (fix2
    fix 4). Returns (status, fixes): status is 'pass', 'fail', or
    'unparseable'; fixes are 'CHUNK n: ...' lines for the repair pass.
    ANY deviation - a reasoning transcript, commentary, a PASS carrying
    FIX lines, a FAIL with none, a verdict for the wrong chunk - is
    'unparseable', and the caller treats that as the check FAILING: an
    unreadable check can never certify a chunk. (The first run's check
    stage emitted deliberation on all three cards and the pipeline
    proceeded as if checked.)"""
    lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
    if not lines:
        return "unparseable", []
    m = _NP_CHECK_HEAD_RE.match(lines[0])
    if not m or int(m.group(1)) != idx:
        return "unparseable", []
    verdict = m.group(2).upper()
    fixes = []
    for ln in lines[1:]:
        fm = re.match(r"^FIX\s*:\s*(.+)$", ln, re.I)
        if not fm:
            return "unparseable", []
        fixes.append(f"CHUNK {idx}: {fm.group(1).strip()}")
    if verdict == "PASS" and fixes:
        return "unparseable", []
    if verdict == "FAIL" and not fixes:
        return "unparseable", []
    return ("pass" if verdict == "PASS" else "fail"), fixes


def _np_model_check(task, plan, corrections, draft):
    """Returns (fix_lines, chunks, checked_count, error). Each fix line
    keeps its 'CHUNK n:' tag so the repair pass can find its chunk.
    `error` is a string when the CHECK STAGE ITSELF FAILED - a chunk
    call died, or a chunk's output could not be parsed into the strict
    format - and the card then cannot complete this attempt: a failed
    or unreadable check is never a pass (fix2 fix 4)."""
    chunks = _np_chunks(draft)
    fixes, checked = [], 0
    for i, chunk in enumerate(chunks[:NP_MAX_CHECK_CHUNKS], 1):
        user = (f"SPEC (excerpt):\n{_np_cap(task['spec'], 1200)}\n\n"
                f"{_np_contract_block(task)}"
                f"PLAN:\n{_np_cap(plan, 2000)}\n\n"
                f"PLAN CORRECTIONS:\n{_np_cap(corrections, 600) if corrections else '(none)'}\n\n"
                f"DRAFT CHUNK {i} OF {len(chunks)}:\n{_np_cap(chunk, 2100)}\n\n"
                "Compare this chunk against the plan and the spec. Answer "
                "in EXACTLY this format and nothing else:\n"
                f"CHECK CHUNK {i}: PASS\n"
                "or:\n"
                f"CHECK CHUNK {i}: FAIL\n"
                "FIX: <one concrete fix, one line>\n"
                "FIX: <another fix, if any>\n"
                "PASS means the chunk is faithful - no FIX lines. FAIL "
                "requires at least one FIX line, each naming a concrete "
                "divergence: code that breaks the plan, plan steps "
                "missing from the code, behavior the spec forbids or "
                "never granted, stubs or placeholders where the plan "
                "promised a body. Any other text - reasoning, commentary, "
                "restating the chunk - makes the check unreadable, and "
                "an unreadable check is counted as a FAILED check.")
        # fix7: the check reads ONLY the visible content channel (the
        # split call), never the reasoning channel: the merged resolution
        # used to hand the parser the model's deliberation whenever the
        # verdict had not reached content, and the strict parser rightly
        # called it unparseable - failing cards for a plumbing fault, not
        # a draft fault. An empty or unparseable reply retries the CALL
        # (with a format reminder) up to NP_CHECK_CALL_TRIES total tries
        # before the stage fails the card.
        status, chunk_fixes = "unparseable", []
        reminder = ""
        for _try in range(NP_CHECK_CALL_TRIES):
            try:
                out, _reasoning = _np_call_split(
                    "You are checking a draft against its plan and "
                    "spec. Output only the strict check format.",
                    user + reminder, NP_CHECK_MAX_TOKENS)
            except Exception as e:
                return fixes, chunks, checked, \
                    f"model check chunk {i} call failed ({e})"
            if out.strip():
                status, chunk_fixes = _np_parse_chunk_check(out, i)
            if status != "unparseable":
                break
            reminder = ("\n\nFORMAT REMINDER: your previous reply could "
                        "not be read as a check. Reply with ONLY the "
                        "check format and nothing else: the verdict line "
                        f"CHECK CHUNK {i}: PASS - or CHECK CHUNK {i}: "
                        "FAIL followed by FIX: lines only.")
        if status == "unparseable":
            log(f"{task['id']}: notepad CHECK chunk {i} output unparseable - "
                "the check stage FAILS (an unreadable check is not a pass)")
            return fixes, chunks, checked, \
                (f"model check chunk {i} returned unparseable output "
                 "(off-format text or a reasoning transcript); treated as "
                 "a FAILED check")
        checked += 1
        fixes += chunk_fixes
    return fixes, chunks, checked, ""


# ---- stage 5: REPAIR (one pass over the chunks the fix list names)
def _np_repair_chunk_ok(original, fixed):
    """A repair output may replace its chunk ONLY if it is draft text
    (fix2 fix 2): non-empty CONTENT-channel output, no embedded
    truncation markers, and - when the original chunk carried code
    fences - at least one code fence of its own. Deliberation about the
    chunk fails these by construction; in the first notepad run the
    repair stage's reasoning transcript WAS the shipped answer on two
    of three cards."""
    if not fixed or not fixed.strip():
        return False
    if any(m in fixed for m in _NP_TRUNCATION_MARKERS):
        return False
    if "```" in original and "```" not in fixed:
        return False
    return True


def _np_repair(task, plan, chunks, fixes, global_fixes):
    """One repair call per affected chunk returns that chunk's ENTIRE
    corrected text - from the CONTENT channel only - and the replacement
    lands only if _np_repair_chunk_ok() accepts it as draft text;
    untouched, failed, and rejected chunks keep their original text, so
    a bad repair never loses content and never enters the deliverable.
    global_fixes (mechanical failures + untagged model fixes) ride in
    every call, and if any exist the final chunk is always a target:
    missing sections and interfaces are appended at the end, their
    natural place. Returns (new_text, repaired_count, target_count):
    repaired_count == 0 with target_count > 0 means the repair pass
    produced no draft text, and the caller fails the card (fix2 fix 2)."""
    by_chunk, targets = {}, set()
    for fx in fixes:
        m = re.match(r"(?:[-*]\s*)?CHUNK\s+(\d+)\s*[:\-]", fx, re.I)
        if m and 1 <= int(m.group(1)) <= len(chunks):
            by_chunk.setdefault(int(m.group(1)), []).append(fx)
            targets.add(int(m.group(1)))
    if global_fixes and chunks:
        targets.add(len(chunks))
    new_chunks, repaired = list(chunks), 0
    for idx in sorted(targets):
        fix_text = "\n".join(by_chunk.get(idx, []) + global_fixes)
        user = (f"PLAN (excerpt):\n{_np_cap(plan, 1000)}\n\n"
                f"{_np_contract_block(task)}"
                f"FIXES TO APPLY:\n{_np_cap(fix_text, 1200)}\n\n"
                f"ORIGINAL CHUNK:\n{_np_cap(chunks[idx - 1], 2200)}\n\n"
                "Apply ONLY the listed fixes and output the ENTIRE corrected "
                "chunk, nothing else - no commentary, no explanation, no "
                "extra fences around the whole chunk.")
        try:
            fixed, _reasoning = _np_call_split(
                "You repair one chunk of a draft. Output the corrected "
                "chunk only.", user, NP_REPAIR_MAX_TOKENS)
        except Exception as e:
            log(f"{task['id']}: notepad REPAIR chunk {idx} failed ({e}) - original kept")
            fixed = ""
        if _np_repair_chunk_ok(chunks[idx - 1], fixed):
            new_chunks[idx - 1] = fixed if fixed.endswith("\n") else fixed + "\n"
            repaired += 1
        elif fixed.strip():
            log(f"{task['id']}: notepad REPAIR chunk {idx} returned non-draft "
                "text (prose/deliberation) - REJECTED, original chunk kept")
    return "".join(new_chunks), repaired, len(targets)


def _np_check_and_repair(task, plan, corrections, draft):
    """CHECK + REPAIR over an in-memory draft. Returns (final_text,
    check_report, gate_ok). NOTHING is filed here: _draft_notepad files
    answer.md only when gate_ok, so a failed gate can never leave a
    deliverable behind (fix2 fixes 2 + 5). gate_ok requires ALL of:
    the model check stage ran clean (no failed/unparseable chunk), a
    repair pass - when one was called for - landed at least one chunk
    of real draft text, and the final text passes every structural
    gate entry in _np_mechanical()."""
    mech_before = _np_mechanical(task, plan, draft)
    fixes, chunks, checked, check_error = _np_model_check(task, plan, corrections, draft)
    global_fixes = [f"MECHANICAL: {name} - {detail}" for name, ok, detail in mech_before if not ok]
    global_fixes += [fx for fx in fixes
                     if not re.match(r"(?:[-*]\s*)?CHUNK\s+\d+\s*[:\-]", fx, re.I)]
    lines = ["# Check - structural gate, before repair (supervisor, deterministic)", ""]
    lines += [f"- [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail and not ok else "")
              for name, ok, detail in mech_before]
    lines += ["", f"# Check - model fix list ({checked} chunk(s) checked)", ""]
    if check_error:
        lines += [f"- CHECK STAGE FAILED: {check_error}"]
    lines += [f"- {fx}" for fx in fixes] or ([] if check_error else ["- (no fixes raised)"])
    if len(chunks) > NP_MAX_CHECK_CHUNKS:
        lines += [f"- note: {len(chunks) - NP_MAX_CHECK_CHUNKS} chunk(s) beyond the check "
                  "cap were not model-checked; the structural gate covers the whole answer"]
    final = draft
    attempted_repair = bool(fixes or global_fixes) and not check_error
    n_fixed = 0
    if check_error:
        outcome = ("repair not attempted - the check stage failed, so there is "
                   "no trustworthy fix list to repair against")
    elif attempted_repair:
        new_draft, n_fixed, n_targets = _np_repair(task, plan, chunks, fixes, global_fixes)
        if n_fixed:
            final = new_draft
            outcome = (f"repair pass rewrote {n_fixed} of {n_targets} targeted "
                       "chunk(s); structural gate re-run on the result below")
        else:
            outcome = (f"repair pass produced NO usable draft text (0 of {n_targets} "
                       "targeted chunk(s) landed) - the card fails")
    else:
        outcome = "no repair attempted (both checks clean)"
    mech_after = _np_mechanical(task, plan, final)
    if final != draft:
        lines += ["", "# Structural gate, after repair", ""]
        lines += [f"- [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail and not ok else "")
                  for name, ok, detail in mech_after]
    if final != draft:
        # fix13 REGRESSION GUARD: a repair may only ever improve the
        # structural gate. If the repaired text fails MORE entries
        # than the draft it was handed, the repair is discarded and
        # the original draft is what gets judged - the Oct 20 tally
        # showed repair deleting finished definitions and leaving
        # unclosed fences behind (1328: 1 failing entry before
        # repair, 6 after). Equal counts keep the repaired text: it
        # addressed the fix list without making the gate worse.
        fails_before = sum(1 for _n, ok, _d in mech_before if not ok)
        fails_after = sum(1 for _n, ok, _d in mech_after if not ok)
        if fails_after > fails_before:
            lines += ["", "# Regression guard (fix13)", "",
                      f"- REGRESSION GUARD: the repair made the structural gate worse "
                      f"({fails_before} -> {fails_after} failing entries) - the repaired "
                      f"text is discarded and the original draft is kept"]
            log(f"{task['id']}: notepad REGRESSION GUARD kept the original draft "
                f"(repair took the gate from {fails_before} to {fails_after} failing entries)")
            outcome += " - SUPERSEDED by the regression guard: original draft kept"
            final = draft
            mech_after = mech_before
    gate_ok = not check_error and all(ok for _name, ok, _detail in mech_after)
    if attempted_repair and n_fixed == 0:
        gate_ok = False
    lines += ["", f"Repair outcome: {outcome}",
              f"Completion gate: {'PASS' if gate_ok else 'FAIL'}"]
    return final, "\n".join(lines) + "\n", gate_ok


def _np_draft_standard(task):
    """fix15: the standard single-flow draft, run INSIDE the pipeline
    in place of the notepad part-drafter. Cory's ruling (Oct 21) plus
    the four-review panel's consensus: the plan/notepad mediation was
    costing more fidelity than it bought - the pipeline's plan, scan,
    check, repair and gate stages all still run; only drafting goes
    back to the direct route that kept completing the cards the
    notepad path failed.

    Prompt discipline mirrors the base path (_draft_base): spec +
    brief + CONTRACT + task through the base llm() stitcher, with
    the contract re-injected into every continuation by llm() itself.
    Two honest differences from _draft_base: the spec is head-capped
    at the pipeline's draft cap (the pipeline's window budget), and
    the brief rides along (the pipeline's seats all read it). The
    plan and scan corrections are deliberately NOT inputs here - the
    standard draft never read them, the check stage judges the draft
    against them, and keeping this stage to the base discipline is
    what makes the E1 A/B readable. Returns (text, parts)."""
    user = (f"SPEC:\n{_np_cap(task['spec'], NP_SPEC_DRAFT_TOKENS)}\n\n"
            f"{_np_brief_block(task)}"
            f"{_np_contract_block(task)}"
            f"TASK:\n{task['prompt']}")
    return llm(_TEXT_SYSTEM, user,
               contract_block=_np_contract_block(task))


def _draft_notepad(task):
    """The notepad pipeline for one text task. Returns True ONLY when
    the final answer passes the structural completion gate (fix2 fix
    5). Raises when an early stage fails (PLAN, or a DRAFT stage that
    produced no draft text) - text_do then falls back to the base draft,
    as before, because nothing certifiable was invested yet. A GATE
    failure is NOT an exception: the refused text files as
    answer.rejected.md beside a check.md that says why, answer.md is
    never written, and the False return sends the task down the normal
    attempts/cooldown path with the queue file left in place."""
    _np_tok_reset()
    tok_start = _np_tok_snap()
    seats = {}
    if CREW_ENABLED:
        seats["research"] = ensure_seat(SEAT_RESEARCH_ID, "research")
    plan = _np_plan(task)
    tok_plan = _np_tok_snap()
    corrections = ""
    try:
        corrections = _np_scan(task, plan)
    except Exception as e:
        log(f"{task['id']}: notepad SCAN failed ({e}) - drafting with no corrections list")
    tok_scan = _np_tok_snap()
    # File the paper trail EARLY: the thinking exists on disk even if a
    # later stage dies, and a filing failure never blocks the draft.
    try:
        (out_dir(task) / "plan.md").write_text(
            plan + "\n\n## Scan corrections (the plan, checked against the spec)\n\n"
            + (corrections or "(the scan produced no corrections)"), encoding="utf-8")
    except Exception as e:
        log(f"{task['id']}: plan.md filing failed ({e}) - drafting continues")
    if CREW_ENABLED:
        seats["code"] = ensure_seat(SEAT_CODE_ID, "code")
    if NP_NOTEPAD_DRAFT:
        text, parts, reasoning = _np_draft(task, plan, corrections)
    else:
        # fix15: the notepad part-drafter is OFF - the standard
        # single-flow draft writes this card (plan, scan, check,
        # repair and the completion gate above and below this line
        # are untouched). reasoning stays "": the standard draft's
        # deliberation is never separated out, exactly as on the
        # base path, and nothing here pretends otherwise.
        log(f"{task['id']}: fix15 - notepad draft stage OFF; the standard "
            "draft (contract injected) writes this card")
        text, parts = _np_draft_standard(task)
        reasoning = ""
    tok_draft = _np_tok_snap()
    if not text.strip():
        raise ValueError("notepad draft came back empty")
    if reasoning.strip():
        # Deliberation belongs in the trail, never the answer (fix 1).
        try:
            with (out_dir(task) / "plan.md").open("a", encoding="utf-8") as f:
                f.write("\n\n## Draft-stage reasoning (deliberation - NOT part of the answer)\n\n"
                        + _np_cap_tail(reasoning, 1500) + "\n")
        except Exception as e:
            log(f"{task['id']}: draft reasoning filing failed ({e}) - drafting continues")
    if parts > 1:
        log(f"{task['id']}: answer stitched from {parts} parts (token cap hit)")
    if CREW_ENABLED:
        seats["proof"] = ensure_seat(SEAT_PROOF_ID, "proof")
    final, report, gate_ok = _np_check_and_repair(task, plan, corrections, text)
    # fix9: file the per-stage token table at the end of check.md, on
    # PASS and FAIL alike - a refused draft cost the same tokens as a
    # shipped one, and the burn total Joe grades against needs both.
    tok_end = _np_tok_snap()
    tok_lines = ["", "## Tokens used (estimated: streamed output chunks "
                 "~ output tokens; prompt sizes estimated)", ""]
    tot_out = tot_prompt = 0
    for label, a, b in (("plan", tok_start, tok_plan),
                        ("scan", tok_plan, tok_scan),
                        ("draft", tok_scan, tok_draft),
                        ("check + repair", tok_draft, tok_end)):
        o, pr = b["out"] - a["out"], b["prompt"] - a["prompt"]
        tot_out += o
        tot_prompt += pr
        tok_lines.append(f"- {label}: ~{o} out / ~{pr} prompt")
    tok_lines.append(f"- TOTAL: ~{tot_out} out / ~{tot_prompt} prompt")
    if CREW_ENABLED:
        # fix13: which models actually sat in the crew seats for this
        # card - the grading provenance for the crew trial.
        tok_lines.append(f"- seats (fix13 crew): research={seats.get('research')} "
                         f"code={seats.get('code')} proof={seats.get('proof')}")
    report += "\n".join(tok_lines) + "\n"
    try:
        (out_dir(task) / "check.md").write_text(report, encoding="utf-8")
    except Exception as e:
        log(f"{task['id']}: check.md filing failed ({e})")
    ans = out_dir(task) / "answer.md"
    if gate_ok:
        ans.write_text(final, encoding="utf-8")
        log(f"{task['id']}: notepad completion gate PASS - answer filed")
        return True
    try:
        (out_dir(task) / "answer.rejected.md").write_text(final, encoding="utf-8")
        ans.unlink(missing_ok=True)  # a refused text is never left as a deliverable
    except Exception as e:
        log(f"{task['id']}: rejected-draft filing failed ({e})")
    log(f"{task['id']}: notepad completion gate FAILED - card not completed; "
        "see check.md (refused text filed as answer.rejected.md)")
    return False


def text_do(task, item):
    if not ensure_llm():
        return False
    try:
        return _draft_notepad(task)
    except Exception as e:
        log(f"{task['id']}: notepad path failed ({e}) - falling back to the standard draft")
        return _draft_base(task)


# ---- test: shuffled ctest runs against the test build (Claude's T2 pattern)
def test_items(task):
    return [f"run{k:02d}" for k in range(1, 11)]


def test_do(task, item):
    logf = out_dir(task) / f"{item}.log"
    with logf.open("w", encoding="utf-8") as f:
        r = subprocess.run([str(CTEST_BAT)], cwd=str(TEST_BUILD), stdout=f, stderr=subprocess.STDOUT)
    return logf.exists() and "tests passed" in logf.read_text(encoding="utf-8", errors="replace")


# ---- image: the task's own Prompt is the positive; ## Negative wins (PIPE-007)
def image_items(task):
    raw = task.get("items", "")
    names = [ln.strip("- ").strip() for ln in raw.splitlines() if ln.strip()]
    return names or ["v1", "v2", "v3", "v4"]


def image_size(task):
    m = re.search(r"(\d{3,4})\s*x\s*(\d{3,4})", task.get("size", ""))
    return (int(m.group(1)), int(m.group(2))) if m else (832, 1216)


def image_do(task, item):
    if not ensure_comfy():
        return False
    positive = f"{task['prompt']}, {STYLE}" if task["prompt"] else task["title"]
    negative = task.get("negative", "").strip() or DEFAULT_NEGATIVE
    w, h = image_size(task)
    seed = random.Random(f"{task['stem']}/{item}").randrange(1 << 31)
    imgs = comfy_txt2img(positive, negative, w, h, f"sp/{task['id']}-{item}", seed)
    for p in imgs:
        shutil.copy2(p, out_dir(task) / f"{task['id']}-{item}{p.suffix}")
    return bool(imgs)


# ---- texture: one tileable PBR set per material (Claude's runner, kept as-is:
# albedo from SDXL, seamless blend, derived maps labeled draft quality)
def texture_items(task):
    m = re.search(r"(?:for|:)\s*(.+?)\.?\s*(?:One folder|$)", task["prompt"].split("\n")[0])
    names = [s.strip().rstrip(".") for s in (m.group(1) if m else task["prompt"]).split(",")]
    return [re.sub(r"[^a-z0-9]+", "-", n.lower()).strip("-") for n in names if n]


def texture_do(task, item):
    if not ensure_comfy():
        return False
    import numpy as np
    from PIL import Image
    material = item.replace("-", " ")
    positive = (f"seamless tileable texture of {material}, flat top-down orthographic, even diffuse lighting, no "
                f"shadows, no highlights, fills the frame, weathered and aged, high detail, {STYLE}")
    negative = task.get("negative", "").strip() or (DEFAULT_NEGATIVE + ", perspective, horizon, objects, frame, border")
    seed = random.Random(f"{task['stem']}/{item}").randrange(1 << 31)
    imgs = comfy_txt2img(positive, negative, 1024, 1024, f"sp/{task['id']}-{item}", seed)
    if not imgs:
        return False
    d = out_dir(task) / item
    d.mkdir(parents=True, exist_ok=True)
    a = np.asarray(Image.open(imgs[0]).convert("RGB")).astype(np.float32) / 255.0
    h, w, _ = a.shape
    sh = np.roll(np.roll(a, h // 2, 0), w // 2, 1)
    yy, xx = np.mgrid[0:h, 0:w]
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)).astype(np.float32)
    wgt = np.clip(edge / (0.25 * min(w, h)), 0.0, 1.0)[..., None]
    alb = a * wgt + sh * (1.0 - wgt)
    Image.fromarray((alb * 255).astype(np.uint8)).save(d / "albedo.png")
    lum = alb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    gx = (np.roll(lum, -1, 1) - np.roll(lum, 1, 1)) * 2.0
    gy = (np.roll(lum, -1, 0) - np.roll(lum, 1, 0)) * 2.0
    n = np.dstack([-gx, -gy, np.ones_like(lum)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8)).save(d / "normal.png")
    rough = np.clip(0.55 + 0.35 * (1.0 - lum) + 0.1 * np.abs(gx + gy), 0.0, 1.0)
    occl = np.clip(0.6 + 0.4 * lum / max(float(lum.max()), 1e-4), 0.0, 1.0)
    metal = np.zeros_like(lum) + (0.9 if any(k in item for k in ("iron", "bronze")) else 0.0)
    Image.fromarray((rough * 255).astype(np.uint8)).save(d / "roughness.png")
    Image.fromarray((np.dstack([occl, rough, metal]) * 255).astype(np.uint8)).save(d / "orm.png")
    Image.fromarray((np.tile(alb, (3, 3, 1)) * 255).astype(np.uint8)).resize((1536, 1536)).save(d / "tile-3x3-check.png")
    (d / "NOTE.txt").write_text("albedo: SDXL + seamless blend. normal / roughness / ORM: DERIVED from the albedo "
                                "(draft quality) - replace with an artist or photogrammetry pass before shipping.\n",
                                encoding="utf-8")
    return True


# ---- selftest: 4 short LLM items (exercises START / PAUSE / RESUME / UNLOAD)
def selftest_items(task):
    return ["s1", "s2", "s3", "s4"]


def selftest_do(task, item):
    if not ensure_llm():
        return False
    reply, _ = llm("Reply in one short line.", f"Self-test item {item}: say ready.", max_tokens=400, max_parts=1)
    (out_dir(task) / f"{item}.txt").write_text(reply + "\n", encoding="utf-8")
    time.sleep(8)  # long enough to PAUSE / UNLOAD mid-task
    return True


RUNNERS = {
    "selftest": (selftest_items, selftest_do),
    "text": (text_items, text_do),
    "test": (test_items, test_do),
    "image": (image_items, image_do),
    "texture": (texture_items, texture_do),
}
# What each kind needs before it can run (name, available?). Kinds with no
# runner yet stay WAITING in the queue and never block the others.
TOOLS = {
    "selftest": ("LM Studio", lambda: LMS.exists()),
    "text": ("LM Studio + local LLM", lambda: LMS.exists()),
    "test": ("test build sp-build\\msvc-ds2 + ctest_shuffled.bat",
             lambda: (TEST_BUILD / "CTestTestfile.cmake").exists() and CTEST_BAT.exists()),
    "image": ("ComfyUI + an SDXL checkpoint", lambda: COMFY_DIR.exists() and checkpoint() is not None),
    "texture": ("ComfyUI + an SDXL checkpoint", lambda: COMFY_DIR.exists() and checkpoint() is not None),
    "upscale": ("a 4x upscale model in ComfyUI models\\upscale_models (runner not built yet)", lambda: False),
    "sound": ("local sound-effect model (not installed)", lambda: False),
    "bed": ("local sound-effect model (not installed)", lambda: False),
    "tts": ("local text-to-speech (not installed)", lambda: False),
    "lora": ("LoRA trainer + approved concept art (not set up)", lambda: False),
    "image3d": ("image-to-3D (ROCm port not validated yet)", lambda: False),
}


def runnable(task):
    kind = task.get("kind", "")
    return kind in RUNNERS and kind in TOOLS and TOOLS[kind][1]()


# ============================================================================= attempts / parking
def attempts_file(task):
    return WORK / task["stem"] / "attempts.json"


def read_attempts(task):
    try:
        return json.loads(attempts_file(task).read_text(encoding="utf-8"))
    except Exception:
        return {"count": 0, "last": 0.0, "mtime": 0.0}


def note_attempt(task, success):
    wdir = WORK / task["stem"]
    wdir.mkdir(parents=True, exist_ok=True)
    a = read_attempts(task)
    a["mtime"] = task["file"].stat().st_mtime
    if success:
        a["count"], a["last"] = 0, 0.0
    else:
        a["count"] = a.get("count", 0) + 1
        a["last"] = time.time()
    attempts_file(task).write_text(json.dumps(a), encoding="utf-8")


def cooling_down(task):
    """A failed task waits out its cooldown (or its attempts are spent)
    unless its queue file changed since the failures - a fixed task file
    deserves a fresh try."""
    a = read_attempts(task)
    try:
        if a.get("mtime") and abs(a["mtime"] - task["file"].stat().st_mtime) > 0.01:
            return False  # file edited since the failures: retry now
    except Exception:
        pass
    if a.get("count", 0) >= MAX_ATTEMPTS:
        return True  # parked until the file changes or attempts.json is deleted
    return a.get("count", 0) > 0 and (time.time() - a.get("last", 0)) < RETRY_COOLDOWN


# ============================================================================= task execution
def run_task(task):
    """Runs a task's unfinished items. True = task complete."""
    items_fn, do_fn = RUNNERS[task["kind"]]
    wdir = WORK / task["stem"]
    wdir.mkdir(parents=True, exist_ok=True)
    plan = wdir / "plan.txt"
    if not plan.exists():
        plan.write_text("\n".join(items_fn(task)) + "\n", encoding="utf-8")
    items = [x for x in plan.read_text(encoding="utf-8").splitlines() if x]
    donef = wdir / "done.txt"
    done = set(donef.read_text(encoding="utf-8").splitlines()) if donef.exists() else set()
    log(f"{task['id']} {task['title']}: {len([x for x in items if x in done])}/{len(items)} done, continuing")
    try:
        spec_kb = task["file"].stat().st_size / 1024.0
        log(f"{task['id']}: spec is {spec_kb:.1f} KB (a big spec predicts a long, multi-part draft)")
    except Exception:
        pass
    ticker(state="working", task=task["stem"], item="", part=0, parts=0, tokens=0, force=True)
    for item in items:
        if item in done:
            continue
        ticker(state="working", task=task["stem"], item=item, force=True)
        if paused():
            log(f"PAUSE: {task['id']} stops after its last finished item (resumes at {item})")
            return False
        try:
            ok = do_fn(task, item)
        except Exception as e:  # log and move on; never die silently
            log(f"FAIL {task['id']}/{item}: {e}")
            ok = False
        if ok:
            done.add(item)
            donef.write_text("\n".join(sorted(done)) + "\n", encoding="utf-8")
            log(f"{task['id']}/{item} done")
        else:
            log(f"{task['id']}/{item} failed")
            return False
    return all(x in done for x in items)


def category_for(task):
    return (task.get("out") or {"text": "writing", "image": "art", "texture": "textures"}.get(task["kind"], "misc")).strip()


def archive(task):
    """Finished: move the prompt .md AND everything it made into
    media\\<category>\\<task>\\, then copy code/writing results to the local
    Dropbox sp-joe (best effort - media is the archive of record)."""
    cat = category_for(task)
    dest = MEDIA / cat / task["stem"]
    dest.mkdir(parents=True, exist_ok=True)
    dest_task = dest / task["file"].name
    dest_task.unlink(missing_ok=True)  # a re-run stem replaces its old prompt file
    shutil.move(str(task["file"]), str(dest_task))
    wdir = WORK / task["stem"]
    if wdir.exists():
        for p in wdir.iterdir():
            if p.name != "attempts.json":
                target = dest / p.name
                if p.is_dir() and target.exists():
                    # Re-run of an already-archived stem (the seat exam
                    # ran 808-817 twice): shutil.move of a directory onto
                    # an EXISTING directory nests it inside instead of
                    # replacing it - that is how the notepad trio landed
                    # in output/output/ on the second run (fix2 fix 6).
                    # The fresh run's folder replaces the old wholesale,
                    # so results always land at <cat>\<stem>\output\.
                    shutil.rmtree(target)
                shutil.move(str(p), str(target))
        shutil.rmtree(wdir, ignore_errors=True)
    log(f"DONE {task['id']} {task['title']} -> media\\{cat}\\{task['stem']}")
    if cat in ("code", "writing") and SPJOE.exists():
        try:
            ddest = SPJOE / cat / task["stem"]
            if ddest.exists():
                shutil.rmtree(ddest)
            shutil.copytree(dest, ddest)
            log(f"{task['id']}: copied to Dropbox sp-joe\\{cat}\\{task['stem']}")
        except Exception as e:
            log(f"{task['id']}: Dropbox copy failed ({e}) - the media copy is safe")


# ============================================================================= commands
def cmd_run():
    if running_pid():
        print("Already running.")
        return 0
    CONTROL.mkdir(parents=True, exist_ok=True)
    PAUSEFILE.unlink(missing_ok=True)  # START / RESUME clears a pause
    PIDFILE.write_text(str(os.getpid()))
    keep_awake(True)
    log("WATCHER START: standing watch over the queue (rescans every "
        f"{RESCAN_SECONDS}s when idle; UNLOAD stops it)")
    ticker(state="watching", task="", item="", part=0, parts=0, force=True)
    last_wait_note = ""
    try:
        while True:
            if paused():
                # PAUSE: hold position, models stay loaded for a fast resume.
                print(f"[{datetime.datetime.now():%H:%M:%S}] PAUSED - holding (RESUME to continue, UNLOAD to stop)",
                      flush=True)
                ticker(state="paused")
                time.sleep(10)
                continue
            tasks = [parse_task(p) for p in queue_files()]
            ready = [t for t in tasks if runnable(t) and not cooling_down(t)]
            if ready:
                nxt = ready[0]  # filename order
                try:
                    if run_task(nxt):
                        note_attempt(nxt, True)
                        archive(nxt)
                    else:
                        if not paused():
                            note_attempt(nxt, False)
                except Exception as e:
                    log(f"FAIL {nxt['id']}: {e}")
                    note_attempt(nxt, False)
                continue
            # Nothing runnable right now: say why ONCE per change, then idle.
            if not tasks:
                note = "QUEUE EMPTY - standing by for new tasks"
            else:
                waits = "; ".join(f"{t['id']} ({TOOLS.get(t.get('kind', ''), ('unknown kind',))[0]})"
                                  if not runnable(t) else f"{t['id']} (cooling down / parked)"
                                  for t in tasks)
                note = f"WAITING: {waits}"
            if note != last_wait_note:
                log(note)
                last_wait_note = note
            print(f"[{datetime.datetime.now():%H:%M:%S}] idle: {len(tasks)} task(s) in queue, none runnable - "
                  f"rescan in {RESCAN_SECONDS}s", flush=True)
            ticker(state="idle", task="", item="")
            time.sleep(RESCAN_SECONDS)
    except KeyboardInterrupt:
        log("WATCHER STOPPED (keyboard)")
    finally:
        keep_awake(False)
        PIDFILE.unlink(missing_ok=True)
    return 0


def cmd_pause():
    CONTROL.mkdir(parents=True, exist_ok=True)
    PAUSEFILE.write_text("pause\n")
    pid = running_pid()
    log("PAUSE requested" + (": the watcher finishes the item in progress, then holds" if pid
                             else " (no watcher running)"))
    print("Pausing: the current item finishes, then the watcher holds. RESUME continues." if pid
          else "Nothing is running.")
    return 0


def cmd_unload():
    pid = running_pid()
    if pid:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        log("UNLOAD: stopped the watcher now (the item in progress re-runs on next START)")
    PIDFILE.unlink(missing_ok=True)
    PAUSEFILE.unlink(missing_ok=True)
    subprocess.run(["taskkill", "/IM", "ctest.exe", "/T", "/F"], capture_output=True)
    free_gpu()
    log("UNLOAD: models unloaded, ComfyUI stopped, GPU free")
    print("Everything unloaded. Your PC is yours again. START picks up where it stopped.")
    return 0


def cmd_status():
    pid = running_pid()
    print("Watcher:", f"RUNNING (pid {pid})" + (" - PAUSED (holding)" if paused() else "") if pid
          else ("stopped (pause flag set)" if paused() else "stopped"))
    print("Local LLM loaded:", "yes" if llm_loaded() else "no", "| ComfyUI:", "up" if comfy_up() else "off",
          "| SDXL checkpoint:", checkpoint() or "NONE")
    files = queue_files()
    done_count = 0
    if MEDIA.exists():
        done_count = len([p for c in MEDIA.iterdir() if c.is_dir() for p in c.iterdir() if p.is_dir()])
    print(f"\nQueue: {len(files)} task(s) left   |   Completed (media): {done_count}")
    for p in files:
        t = parse_task(p)
        wdir = WORK / t["stem"]
        prog = ""
        if (wdir / "plan.txt").exists():
            n = len([x for x in (wdir / "plan.txt").read_text(encoding="utf-8").splitlines() if x])
            d = len((wdir / "done.txt").read_text(encoding="utf-8").splitlines()) if (wdir / "done.txt").exists() else 0
            prog = f"{d}/{n} items"
        if not runnable(t):
            state = "waiting for " + TOOLS.get(t.get("kind", ""), ("?",))[0]
        elif cooling_down(t):
            a = read_attempts(t)
            state = (f"PARKED after {a.get('count')} failed attempt(s) - edit the task file or delete "
                     f"work\\{t['stem']}\\attempts.json to retry") if a.get("count", 0) >= MAX_ATTEMPTS \
                    else "cooling down after a failure"
        else:
            state = prog or "ready"
        print(f"  {p.stem[:44]:44} {state}")
    if NOW_WORKING.exists():
        age = _mmss(time.time() - NOW_WORKING.stat().st_mtime)
        print(f"\nNow working (Dropbox sp-joe\\NOW-WORKING.txt, {age} old):")
        for ln in NOW_WORKING.read_text(encoding="utf-8", errors="replace").splitlines():
            print(" ", ln)
    print("\nLast log lines:")
    if STATUS.exists():
        for ln in [x for x in STATUS.read_text(encoding="utf-8", errors="replace").splitlines() if "[week]" in x][-8:]:
            print(" ", ln)
    return 0


if __name__ == "__main__":
    print(f"[fix4-drive] base={SP} exists={SP.exists()} spjoe={SPJOE}", flush=True)
    if not SP.exists():
        print("[fix4-drive] WARNING: Drive ShadowPixel folder NOT FOUND at any known location - filings will not reach Joe until the base exists.", flush=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    sys.exit({"run": cmd_run, "pause": cmd_pause, "unload": cmd_unload, "status": cmd_status}[cmd]())
