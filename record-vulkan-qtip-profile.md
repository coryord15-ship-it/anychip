# VULKAN Q-TIP LAUNCH PROFILE — RECORD

Cory's order (Dec 14, 2026, 6:49 PM): "when we run Vulkan, have it so
that it would load our preferences." Deliverable: a saved, runnable
Vulkan launch profile for Q-tip that mirrors the HIP champion config's
preferences, translated honestly to the Vulkan backend — plus this
record of what mapped, what did not, and the fallback where a
preference cannot map.

Artifacts:
- `qtip-vulkan-launch.sh` (beside this record; also installed on the
  box at `/home/cory/qtip-vulkan-launch.sh` by the verification job) —
  the runnable profile.
- Sources: `record-champion-profile.md` (the champion config, verbatim)
  and `record-vulkan-comparison.md` (the Vulkan lane's measured facts),
  both beside this record. Nothing in this profile is claimed beyond
  those two records.

## The champion preferences being mirrored

From record-champion-profile.md (the config that produced the
campaign's champion numbers, and the config the live HIP Q-tip server
runs now): stock Qwen4-35B-A3B UD Q4_K_M split GGUF; RX 9070 XT alone
(HIP_VISIBLE_DEVICES=0, name-asserted); -ngl 99; --n-cpu-moe 20;
-c 131072; KV cache q8_0 (-ctk q8_0 -ctv q8_0); threads = llama.cpp
default (no -t pin; bench reported 12); loopback llama-server on port
8080; HF_HUB_OFFLINE=1; and two HIP-stack protections in the launch
environment: TENSILE_AUTO_GSU_ALGO=1 and
HIPBLASLT_TENSILE_LIBPATH=/home/cory/hipblaslt-override/library
(the 14 corrected kernel picks). The Build 4 side-installed hipBLASLt
is NOT part of the champion (parked by Cory's ruling) and is not part
of this profile either.

## The mapping — preference by preference

| Champion preference (HIP) | Vulkan profile | Verdict |
|---|---|---|
| Model: Qwen4-35B-A3B UD Q4_K_M split GGUF | Same files, `-m` on shard 1 | **Maps 1:1** — llama.cpp-level, backend-independent |
| Full GPU offload `-ngl 99` | `-ngl 99` | **Maps 1:1** |
| Expert placement `--n-cpu-moe 20` | `--n-cpu-moe 20` | **Maps 1:1** — a ggml graph-placement flag, not a backend flag |
| Context `-c 131072` | `-c 131072` | **Maps 1:1** |
| KV cache q8_0 (`-ctk q8_0 -ctv q8_0`) | Same flags | **Maps 1:1** — and it matters that the champion's KV choice is q8_0: see the bf16 row below |
| Threads: llama.cpp default, no pin | No `-t` pin | **Maps 1:1** — pinning a thread count would be a new preference, not a copy |
| Serve on loopback, port 8080 | `--host 127.0.0.1 --port 8080` | **Maps 1:1** |
| HF_HUB_OFFLINE=1 | Same env | **Maps 1:1** |
| Device pin HIP_VISIBLE_DEVICES=0 + name-assert | GGML_VK_VISIBLE_DEVICES=0 + pre-launch name-assert in the script | **Maps, different mechanism** — Vulkan-loader-level pin instead of HIP runtime pin. The assert mechanism (pin set → backend reports exactly the pinned card) was proven in the comparison series' recon, job opt-remain-vulkan-03/03b |
| TENSILE_AUTO_GSU_ALGO=1 (guard vs the hipBLASLt GSU garbage-tile bug) | **Not set** | **Not applicable — deliberately not carried over.** The bug lives in hipBLASLt's Tensile split-K reduction; ggml-vulkan never loads hipBLASLt or Tensile. Setting it would be cargo-culting a HIP guard onto a stack it cannot affect. The Vulkan lane's correctness evidence stands on its own: the comparison's greedy spot-check produced token-identical output to HIP on both cards |
| HIPBLASLT_TENSILE_LIBPATH override (14 corrected picks) | **Not applied** | **Not applicable.** The picks are hipBLASLt solution indices; ggml-vulkan compiles its own SPIR-V kernels and has no solution table to override. No fallback exists or is needed: the comparison measured the consequence directly — Vulkan matched or beat the HIP+override stack on every measured cell (5700 XT pp128 2.30× / tg32 +15%; 9070 XT 3B tg128 +32%; 0.5B parity) |
| Build 4 side hipBLASLt as default | Not used | **Not applicable** (same reason; also parked on the HIP side by Cory's ruling) |

## What does not exist on RADV (measured, from the comparison record)

The ggml-vulkan device listing on this box (Mesa RADV 25.2.8, Vulkan
1.4.318) reports, verbatim from the backend's own probe:

- **bf16: 0 on both cards.** Preference impact on THIS profile: none —
  the champion's KV choice is q8_0 and the weights are Q4_K_M. But it
  is a real non-mapping for any future bf16 preference (e.g. bf16 KV
  cache): on this lane it cannot be honored; the fallback is q8_0 or
  f16 KV. Recorded so nobody discovers it by surprise.
- **int dot: 0 on both cards.** No user-facing flag exists; ggml-vulkan
  selects its non-int-dot kernels at runtime. Measured consequence:
  none adverse in the comparison — Q4_K_M ran at the recorded speeds
  (the int-dot fast path is closed, the lane still won its cells).
- **Cooperative matrix:** present on the 9070 XT (KHR_coopmat),
  absent on the 5700 XT (RDNA1). Automatic — nothing to set; noted
  because it is part of why the two cards' Vulkan ceilings differ.
- **RADV conformance:** RADV's own standing warning, quoted in the
  comparison record: "radv is not a conformant Vulkan implementation,
  testing use only." The lane is measured-good on this box; the
  warning is part of the record, not hidden.

## The one cost with no HIP analog

First load of a model on the Vulkan lane pays a one-time shader-compile
warm-up (~13 s wall for the 0.5B, ~78 s wall for the 3B, Dec 14
comparison; the 35B's is unmeasured). It is a cold-start tax, not a
rate tax; a server left up pays it once. The HIP champion pays no
equivalent. Anyone bouncing Q-tip onto this lane should expect a
slower first minute, then the measured rates.

## Verification status

- **Staged:** Dec 14, 2026, while the AIME 2026 series is live. The
  HIP Q-tip server (build-hip-mgr, port 8080) is UP and the AIME
  slices are running against it — it was NOT disturbed: no job in
  this task kills, signals, or shares a GPU with it.
- **Static + smoke verification:** (filled in by the verification
  jobs — see below)
- **Full verification load (35B on the 9070 XT via this profile):**
  PENDING as of this record. It cannot run while the HIP Q-tip owns
  the 9070 — and Q-tip stays up by Cory's standing order — so it runs
  at the first natural bounce window after the AIME series completes,
  with: server answering /health + /v1/models on loopback, a smoke
  generation, a warm tg sanity number against the champion's band,
  and the network watch. Command on the box:
  `/home/cory/qtip-vulkan-launch.sh` (defaults ARE the profile).

## VERIFICATION RESULTS

(Appended Dec 14, 2026, ~6:57–7:05 PM EST. Jobs vulkanprofile-01-recon,
-01b-locate, -02-smoke, -03-cleanup via the Linux Joe Link agent,
interleaved between AIME slices; the HIP Q-tip was never signalled,
reconfigured, or shared a GPU with any of them.)

**Static verification — PASS (job 01-recon).**
- build-vulkan binaries present (llama-server / llama-bench / llama-cli,
  Dec 10 build @ f7c9e79).
- The Vulkan build's own `llama-server --help` confirms every flag the
  profile uses exists on this backend: `-ngl`, `--n-cpu-moe`, `-ctk`,
  `-ctv`, `--host`, `--port`.
- Device listing with the profile's pin mechanism, verbatim from the
  backend: pin 0 → "0 = AMD Radeon RX 9070 XT (RADV GFX1201) …
  fp16: 1 | bf16: 0 | … | int dot: 0 | matrix cores: KHR_coopmat";
  pin 1 → "0 = AMD Radeon RX 5700 XT (RADV NAVI10) … matrix cores:
  none", 8,164 MiB free. The script's name-assert greps exactly this
  listing, so the assert mechanism is proven against the real output.
- The same listing showed the 9070 XT with only 297 MiB free — the HIP
  Q-tip's residency, i.e. the full verification load physically cannot
  run until a bounce window (see below).

**Smoke verification — PASS (job 02-smoke).** The profile script
itself, run on the box with test overrides only (QTIP_VK_DEVICE=1 /
QTIP_VK_NAME="RX 5700 XT" / QTIP_MODEL=the comparison's 0.5B file /
QTIP_PORT=8081 — the profile defaults were not edited):
- Script installed at /home/cory/qtip-vulkan-launch.sh (3,528 B,
  bash -n clean); its pre-launch name-assert passed against the 5700.
- 5700 power/control set to "on" on both PCI functions first
  (standing rule before any gfx1010 load); read back "on".
- Server healthy on loopback :8081 after 20 s (incl. shader-compile
  warm-up for the 0.5B on this lane).
- One greedy completion (the comparison's spot-check prompt, temp 0,
  seed 42): continuation begins " Berlin." — the same first tokens as
  all four runs in the comparison record. Server-reported timing for
  that single short completion: 249.3 tok/s predicted — a sanity
  figure only, NOT a bench number and not comparable to the record's
  tg32; it proves generation works end-to-end through the profile.
- Network watch during the smoke: no non-loopback destinations.
- Shutdown: SIGTERM to the smoke PID only; log shows the server's
  graceful "cleaning up before exit". Job 03-cleanup confirmed the
  PID dead, :8081 silent, and the 5700 back to 8,164 MiB free.
- **Q-tip HIP server untouched, proven:** PID 1092665 with the exact
  champion command line before AND after every job; /health answered
  {"status":"ok"} in jobs 01 and 02. (One 5-second health probe in
  job 03 timed out while an AIME slice was mid-generation; the
  process record was intact — and the longer-timeout recheck
  (job 04) confirmed /health {"status":"ok"} and /v1/models
  answering, PID 1092665 up 1 h 19 m on the exact champion command
  line. The timeout was transient load, nothing more.)

**Full verification load (35B, 9070 XT, profile defaults): still
PENDING** — by design, not by failure. It needs the 9070 free, and
the HIP Q-tip stays up by Cory's order. It runs at the first natural
bounce window after the AIME series completes. Watch-page note: no
new tab was created for this task — the page is mid-series under the
program coordinator (Q-TIP 2026 TESTS live), and a second crew
patching the page concurrently risks the live tab state; this task's
box footprint was four short jobs, and the full-load verification —
the step that would warrant its own tab — has not run yet.
